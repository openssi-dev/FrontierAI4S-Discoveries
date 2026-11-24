"""Independent conservative continuity update with MC reconstruction and RK2."""
import math
import torch


def neighbor(value, direction, axis, periodic):
    if periodic:
        return torch.roll(value, -direction, axis)
    first = value.select(axis, 0).unsqueeze(axis)
    last = value.select(axis, value.shape[axis]-1).unsqueeze(axis)
    if direction == 1:
        return torch.cat([value.narrow(axis, 1, value.shape[axis]-1), last], axis)
    return torch.cat([first, value.narrow(axis, 0, value.shape[axis]-1)], axis)


def minmod3(a, b, c):
    positive = (a > 0) & (b > 0) & (c > 0)
    negative = (a < 0) & (b < 0) & (c < 0)
    magnitude = torch.minimum(torch.minimum(a.abs(), b.abs()), c.abs())
    return torch.where(positive, magnitude, torch.where(negative, -magnitude, 0.))


def rhs(density, velocity, spacing, periodic):
    result = torch.zeros_like(density)
    for j, (dx, wrap) in enumerate(zip(spacing, periodic)):
        axis = j-2
        left = neighbor(density, -1, axis, wrap)
        right = neighbor(density, 1, axis, wrap)
        slope = minmod3(2*(density-left), .5*(right-left), 2*(right-density))
        vn = velocity[j]
        face_velocity = .5*(vn+neighbor(vn, 1, axis, wrap))
        positive = density+.5*slope
        negative = right-.5*neighbor(slope, 1, axis, wrap)
        flux = face_velocity*torch.where(face_velocity >= 0, positive, negative)
        previous_flux = neighbor(flux, -1, axis, wrap)
        if not wrap:
            # Replicated primitive ghost cells: the incoming lower face uses
            # the boundary density and normal velocity directly.
            previous_flux = previous_flux.clone()
            previous_flux.select(axis, 0).copy_(density.select(axis, 0)*vn.select(axis, 0))
        result -= (flux-previous_flux)/dx
    return result


@torch.no_grad()
def forecast(context_density, velocities, dt, extent, periodic=(True,False), cfl=.4, cuda_graph=True):
    """velocities[0] is observed; subsequent entries are chosen forecast velocities."""
    assert velocities.shape[1] == 2 and velocities.shape[-2:] == context_density.shape
    spacing = [float(l)/n for l,n in zip(extent, context_density.shape)]
    maximum = (velocities[:,0].abs()/spacing[0]+velocities[:,1].abs()/spacing[1]).amax().item()
    substeps = max(1, math.ceil(float(dt)*maximum/cfl))
    small_dt = float(dt)/substeps
    density = context_density.clone()
    start_velocity = velocities[0].clone()
    end_velocity = velocities[1].clone()
    fraction = density.new_zeros(())

    def body():
        velocity0 = start_velocity+(end_velocity-start_velocity)*fraction
        velocity1 = start_velocity+(end_velocity-start_velocity)*(fraction+1/substeps)
        stage = density+small_dt*rhs(density, velocity0, spacing, periodic)
        updated = .5*(density+stage+small_dt*rhs(stage, velocity1, spacing, periodic))
        density.copy_(updated)
        fraction.add_(1/substeps)

    graph = None
    if cuda_graph and density.is_cuda:
        initial = density.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(stream)
        density.copy_(initial); fraction.zero_(); torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        density.copy_(initial); fraction.zero_()
    output = []
    minimum = float(density.min())
    for k in range(len(velocities)-1):
        start_velocity.copy_(velocities[k]); end_velocity.copy_(velocities[k+1]); fraction.zero_()
        for _ in range(substeps):
            graph.replay() if graph is not None else body()
        assert torch.isfinite(density).all()
        minimum = min(minimum, float(density.min()))
        output.append(density.clone())
    return torch.stack(output), {'substeps':substeps, 'minimum_density':minimum,
                                'spacing':spacing, 'cfl':cfl, 'cuda_graph':graph is not None}


"""A fixed continuity blend selected on TRAIN; observations remain context-only."""
import math
import numpy as np
import torch


def density_eligible(meta, shape):
    fields = list(meta.get('fields', []))
    bc = list(meta.get('boundary_conditions', []))
    extent = meta.get('domain_extent', [])
    return (len(shape) == 3 and shape[0] == 4 and min(shape[-2:]) > 1
            and fields == ['density', 'pressure', 'velocity_0', 'velocity_1']
            and bc == ['periodic', 'periodic', 'open', 'open']
            and len(extent) == 2 and all(math.isfinite(float(v)) and float(v) > 0 for v in extent)
            and math.isfinite(float(meta.get('dt', 0))) and float(meta.get('dt', 0)) > 0)


@torch.no_grad()
def correct_density(context, prediction, meta, weight, cfl=.4, max_substeps=1024, device='cuda'):
    if len(prediction) == 0 or weight == 0 or not density_eligible(meta, prediction.shape[1:]):
        return prediction
    x = torch.as_tensor(context, device=device, dtype=torch.float32)
    p = torch.as_tensor(prediction, device=device, dtype=torch.float32)
    velocity = torch.cat([x[-1:, 2:4], p[:, 2:4]])
    if not torch.isfinite(velocity).all() or not torch.isfinite(x[-1, 0]).all() or x[-1, 0].min() < 0:
        return prediction
    spacing = [float(v)/n for v, n in zip(meta['domain_extent'], prediction.shape[-2:])]
    maximum = (velocity[:, 0].abs()/spacing[0]+velocity[:, 1].abs()/spacing[1]).amax().item()
    substeps = max(1, math.ceil(float(meta['dt'])*maximum/cfl))
    if substeps > max_substeps:
        return prediction
    try:
        transported, settings = forecast(x[-1, 0], velocity, float(meta['dt']),
                                         meta['domain_extent'], (True, False), cfl, device == 'cuda')
    except RuntimeError:
        # The eager implementation has the same arithmetic if graph capture fails.
        try:
            transported, settings = forecast(x[-1, 0], velocity, float(meta['dt']),
                                             meta['domain_extent'], (True, False), cfl, False)
        except (RuntimeError, AssertionError):
            return prediction
    except AssertionError:
        return prediction
    if not torch.isfinite(transported).all() or settings['minimum_density'] < -1e-7:
        return prediction
    output = prediction.copy()
    output[:, 0] = ((1-weight)*p[:, 0].double()+weight*transported.double()).float().cpu().numpy()
    # Preserve the final physical support projection when the parent has one.
    if np.all(prediction[:, 0] >= 0):
        output[:, 0] = np.maximum(output[:, 0], 0.)
    print('density transport blend:', weight, 'substeps:', substeps, flush=True)
    return output
