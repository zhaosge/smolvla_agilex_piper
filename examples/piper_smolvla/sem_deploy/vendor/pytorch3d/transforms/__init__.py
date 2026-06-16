import torch


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.clamp(x, min=0.0))


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (..., 3, 3) rotation matrix, got {matrix.shape}")

    m00 = matrix[..., 0, 0]
    m01 = matrix[..., 0, 1]
    m02 = matrix[..., 0, 2]
    m10 = matrix[..., 1, 0]
    m11 = matrix[..., 1, 1]
    m12 = matrix[..., 1, 2]
    m20 = matrix[..., 2, 0]
    m21 = matrix[..., 2, 1]
    m22 = matrix[..., 2, 2]

    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )

    quat_by_rijk = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )

    denom = (2.0 * q_abs[..., None]).clamp(min=1e-8)
    quat_candidates = quat_by_rijk / denom
    best = q_abs.argmax(dim=-1)

    gather_idx = best[..., None, None].expand(best.shape + (1, 4))
    return torch.gather(quat_candidates, dim=-2, index=gather_idx).squeeze(-2)


def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    if quaternions.shape[-1] != 4:
        raise ValueError(f"Expected (..., 4) quaternion, got {quaternions.shape}")

    quaternions = quaternions / quaternions.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    r, i, j, k = torch.unbind(quaternions, dim=-1)

    two_s = 2.0
    o = torch.stack(
        [
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ],
        dim=-1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def _axis_angle_rotation(axis: str, angle: torch.Tensor) -> torch.Tensor:
    cos = torch.cos(angle)
    sin = torch.sin(angle)
    one = torch.ones_like(angle)
    zero = torch.zeros_like(angle)

    if axis == "X":
        rot = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
    elif axis == "Y":
        rot = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
    elif axis == "Z":
        rot = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
    else:
        raise ValueError(f"Invalid axis {axis!r}")

    return torch.stack(rot, dim=-1).reshape(angle.shape + (3, 3))


def euler_angles_to_matrix(euler_angles: torch.Tensor, convention: str) -> torch.Tensor:
    if euler_angles.shape[-1] != 3:
        raise ValueError(f"Expected (..., 3) euler angles, got {euler_angles.shape}")
    if len(convention) != 3 or any(axis not in "XYZ" for axis in convention):
        raise ValueError(f"Invalid convention {convention!r}")

    matrices = [
        _axis_angle_rotation(axis, angle)
        for axis, angle in zip(convention, torch.unbind(euler_angles, dim=-1), strict=True)
    ]
    return matrices[0] @ matrices[1] @ matrices[2]


__all__ = [
    "euler_angles_to_matrix",
    "matrix_to_quaternion",
    "quaternion_to_matrix",
]
