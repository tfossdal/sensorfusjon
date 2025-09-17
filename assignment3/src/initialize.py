import numpy as np

from mytypes import Measurement2d, MultiVarGauss
from tuning import EKFParams
from solution import initialize as initialize_solu


def get_init_CV_state(meas0: Measurement2d, meas1: Measurement2d,
                      ekf_params: EKFParams) -> MultiVarGauss:
    """This function will estimate the initial state and covariance from
    the two first measurements"""
    dt = meas1.dt
    z0, z1 = meas0.value, meas1.value
    sigma_a = ekf_params.sigma_a
    sigma_z = ekf_params.sigma_z

    F = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

    F_inv = np.linalg.inv(F)

    H = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ])


    q11 = dt**3 / 3
    q13 = dt**2 / 2
    q33 = dt
    Q = sigma_a**2 * np.array([
        [q11,    0, q13,    0],
        [0,   q11,   0,  q13],
        [q13,    0, q33,    0],
        [0,   q13,   0,  q33]
    ])


    mean = np.hstack((z1, (z1-z0)/dt)) 
    cov = np.block([[sigma_z**2*np.eye(2), sigma_z**2*np.eye(2)/dt],
                    [sigma_z**2*np.eye(2)/dt, (2*sigma_z**2*np.eye(2) + H@F_inv@Q@F_inv.T@H.T)/(dt**2)]])

    init_state = MultiVarGauss(mean, cov)

    # TODO replace this with own code
    # init_state = initialize_solu.get_init_CV_state(meas0, meas1, ekf_params)
    return init_state
