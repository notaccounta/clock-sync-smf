import numpy as np

# ---------------------------------------------------------------------------
# Corrected PTP packet record (V8).
#
# The packet stream is the same physical record used by Algorithm 1:
#   column 1: increments (unused; kept for file compatibility)
#   column 2: skew (master-clock evolution of the slave clock)
#   column 3: up_delay   (slave -> master)
#   column 4: down_delay (master -> slave)
#
# The archived code applied up_delay to the master->slave message and
# down_delay to the slave->master message, i.e. the opposite of the NTP
# generator.  It also stored packet j at index j+1, so the baseline read one
# packet early.  Both issues are corrected here:
#   * Sync (master -> slave) sees down_delay;
#   * Delay_Req (slave -> master) sees up_delay;
#   * estimate_offset[k] is the observation of packet k (no dummy entry).
# ---------------------------------------------------------------------------


def generate_data(duration=200, sigma_eta=1e-9, up_propagation=1e-5,
                  down_propagation=1e-5, delta_t=1):
    data = np.loadtxt('random_sync_data.txt', delimiter='\t')
    increments, skew_series, up_delay, down_delay = data.T

    times_ntp = int(duration / (1.0 / 32.0))
    assert len(increments) == times_ntp, (
        f"data length {len(increments)} does not match the {times_ntp} packets "
        f"required for duration={duration}")
    assert len(skew_series) == times_ntp and len(up_delay) == times_ntp \
        and len(down_delay) == times_ntp

    times = int(duration / delta_t)
    # The raw data are sampled at 32 Hz.  For delta_t = 1 s the same packet
    # stream is read at 1 Hz (every 32nd packet); for 1/32 s all packets are
    # used.  Both generators therefore consume the same physical record.
    sample_step = max(1, int(round(delta_t / (1.0 / 32.0))))
    skew_ptp = skew_series[::sample_step]
    up = up_delay[::sample_step]
    down = down_delay[::sample_step]

    record_master = np.zeros(times + 1)
    record_slave = np.zeros(times + 1)
    record_master[0] = 1.0
    record_slave[0] = 1.5
    record_master[1:] = record_master[0] + np.arange(1, times + 1) * delta_t
    record_slave[1:] = record_slave[0] + np.cumsum(
        delta_t * (skew_ptp[:times] + 1))

    processing_delay = 1e-6

    t1 = record_master[:-1]                       # master sends Sync
    t2 = record_slave[:-1] + down[:times]         # slave receives Sync
    t3 = t2 + processing_delay                    # slave sends Delay_Req
    t4 = t1 + down[:times] + up[:times] + processing_delay  # master receives

    # (t2 - t1) - (t4 - t3) = 2 * offset + (down - up); the same sign of the
    # asymmetry as in generate_ntp_data.py.  The processing delay cancels.
    estimate_offset = (t2 - t1 - (t4 - t3)) / 2.0
    estimate_skew = np.zeros(times)
    estimate_skew[1:] = (estimate_offset[1:] - estimate_offset[:-1]) / delta_t

    record_master = record_master[:times]
    record_slave = record_slave[:times]
    true_offset = record_slave - record_master

    return (record_master, record_slave, true_offset,
            estimate_offset, estimate_skew, skew_ptp)


if __name__ == "__main__":
    ptp_master, ptp_slave, ptp_true_offset, ptp_est_offset, ptp_est_skew, ptp_skew = generate_data()
    print(f"PTP data generated: {len(ptp_master)} samples")
