"""C++ temporal estimator adapter; Python only packs inputs and sampling plans."""
from functools import lru_cache
import numpy as np
from deploy.assga_cpp import _assga_cpp
from utils.inference.angular_velocity import _parse_rotation_matrix, validate_angular_velocity_config
from utils.inference.types import AngularVelocityEstimate

@lru_cache(maxsize=128)
def _samples(count, sample_size, plane_iterations, phase_iterations, seed):
    # Precompute NumPy-compatible sampling plans, never fitted results. Matching
    # the original RNG removes sampling differences from native parity checks.
    rng=np.random.default_rng(seed)
    plane=np.asarray([rng.choice(count,size=sample_size,replace=False) for _ in range(plane_iterations)],dtype=np.int32)
    phases=[]
    for offset in (1,2):
        bank=[]
        for n in range(count+1):
            rng=np.random.default_rng(seed+offset)
            bank.append(np.asarray([rng.choice(n,size=2,replace=False) for _ in range(phase_iterations)],dtype=np.int32) if n>=2 else np.empty((0,2),np.int32))
        phases.append(bank)
    return plane,phases[0],phases[1]

def estimate_angular_velocity_cpp(records, config, seed):
    validate_angular_velocity_config(config)
    positions=[]; matrices=[]; times=[]; reprojection=[]; matches=[]
    for i,record in enumerate(records):
        matrix=_parse_rotation_matrix(record.result)
        if matrix is not None:
            positions.append(i);matrices.append(matrix);times.append(record.timed.elapsed_s)
            reprojection.append(record.result.get('geodesic_residual_deg',float('inf')))
            matches.append(record.result.get('effective_match_count',0.))
    positions=np.asarray(positions,dtype=int);times=np.asarray(times,dtype=float)
    if len(matrices)<config.min_inliers:
        return AngularVelocityEstimate.unavailable('Too few valid poses',positions,times)
    plans=_samples(len(matrices),config.ransac_sample_size,config.ransac_iterations,config.phase_ransac_iterations,seed)
    raw=_assga_cpp.temporal_fit(np.vstack(matrices),times,np.asarray(reprojection),np.asarray(matches),*plans,
        config.plane_residual_threshold,config.phase_residual_threshold_rad,config.min_inliers,config.min_phase_r_squared)
    result=AngularVelocityEstimate.unavailable(raw['invalid_reason'],positions,times)
    if 'inliers' not in raw:return result
    indices=np.asarray(raw.pop('inliers'),dtype=int);ref=int(raw.pop('reference_index'))
    result.inlier_record_positions=positions[indices];result.inlier_times_s=times[indices]
    result.reference_record_position=int(positions[ref]);result.reference_time_s=float(times[ref])
    for key,value in raw.items():setattr(result,key,value)
    return result
