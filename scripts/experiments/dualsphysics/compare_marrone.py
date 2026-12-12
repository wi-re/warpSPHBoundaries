"""Compare the Marrone dry-bed dam break with Fig. 5 and Buchner measurements."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

from compare_dambreak import snapshots, write_rows
from run_dambreak import GEOMETRIES, MARRONE_GAUGES, MARRONE_OFFSETS, MARRONE_RADIUS


# Marrone et al. (2011), page 1529 at 170 dpi. Axis calibrations use
# two ticks in each direction. The crops exclude axes and panel text.
PANELS = ((403, 1066, 1008, 1310, 2., 403, 7., 1026, 1269, 1006, 1.,
           (530, 710, 1174, 1284)),
          (398, 1062, 1399, 1675, 3., 398, 7., 962, 1628, 1430, .3,
           (884, 1057, 1399, 1500)))


def pressure_points(image, panel):
    x0, x1, y0, y1, t0, xt0, t1, xt1, yp0, yp1, p1, legend = panel
    crop = image[y0:y1, x0:x1]
    red, green, blue = np.moveaxis(crop.astype(np.int16), -1, 0)
    lab = (red > 150) & (green > 140) & (blue < 100) & (red-blue > 65) & (green-blue > 65)
    numerical = (green > 135) & (green-red > 65) & (green-blue > 55)
    lx0, lx1, ly0, ly1 = legend
    for mask in (lab, numerical):
        mask[ly0-y0:ly1-y0, lx0-x0:lx1-x0] = False
    lab_coords = []
    for item in find_objects(label(lab)[0]):
        ys, xs = item
        if ys.stop-ys.start >= 3 and xs.stop-xs.start >= 3:
            mask = lab[ys, xs]
            rows, columns = np.nonzero(mask)
            lab_coords.append((xs.start+np.mean(columns), ys.start+np.mean(rows)))
    lab_coords.sort()
    numerical_coords = []
    for x, active in enumerate(numerical.T):
        hits = np.flatnonzero(active)
        if len(hits):
            numerical_coords.append((x, np.median(hits)))

    def coordinates(pixel):
        x, y = np.array(pixel).T
        return t0+(x+x0-xt0)*(t1-t0)/(xt1-xt0), (yp0-y-y0)*p1/(yp0-yp1)

    return coordinates(lab_coords), coordinates(numerical_coords)


def compare(root, bindir, figure):
    dp = .015
    h = .6
    g = 9.81
    records, physical = snapshots(root, bindir, dp, 'marrone')
    length = GEOMETRIES['marrone'][0]
    first = next(r for r in records if r['front_m'] >= length-dp)
    preimpact = [r for r in records if 1.2 < r['front_m'] < length-2*dp and r['time_s'] >= .20]
    slope = np.polyfit([r['time_s'] for r in preimpact], [r['front_m'] for r in preimpact], 1)[0]
    physical.update(front_speed_over_sqrt_gh=slope/np.sqrt(g*h), lab_theoretical_ritter=2.,
                    wall_arrival_time_s=first['time_s'], wall_arrival_time_star=first['time_s']*np.sqrt(g/h))
    (root/'physical-summary.json').write_text(json.dumps(physical, indent=2)+'\n')

    pressures = np.loadtxt(root/'pressure-marrone_Press.csv', delimiter=';', skiprows=4)
    support = np.loadtxt(root/'pressure-marrone_Kcorr.csv', delimiter=';', skiprows=4)
    np.testing.assert_array_equal(pressures[:, :2], support[:, :2])
    times = pressures[:, 1]*np.sqrt(g/h)
    assert len(pressures) == physical['frames']
    pressure = np.where(support[:, 2:] >= .10, pressures[:, 2:]/(1000*g*h), 0.)
    # Integrate each sample's exact projected strip area on the circular
    # diaphragm, assuming the 2D pressure has no spanwise variation.
    edges = np.r_[np.array(MARRONE_OFFSETS)-.005, MARRONE_RADIUS]
    edges = np.clip(edges, -MARRONE_RADIUS, MARRONE_RADIUS)
    weights = np.diff(edges*np.sqrt(np.maximum(0, MARRONE_RADIUS**2-edges**2)) +
                      MARRONE_RADIUS**2*np.arcsin(edges/MARRONE_RADIUS))
    weights /= weights.sum()
    channels = pressure[:, 1:].reshape(len(pressure), len(MARRONE_GAUGES), len(MARRONE_OFFSETS))
    averaged = channels @ weights
    image = np.asarray(Image.open(figure).convert('RGB'))
    assert image.shape[:2] == (1875, 1406)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    stats = {}
    refs = []
    for index, (axis, panel) in enumerate(zip(axes[:2], PANELS, strict=True)):
        (lab_t, lab_p), (ref_t, ref_p) = pressure_points(image, panel)
        ts0, ts1 = (2., 7.3) if index == 0 else (3., 7.7)
        for label_, t, p in [('Buchner experiment', lab_t, lab_p), ('Marrone H/dp=40', ref_t, ref_p)]:
            error = np.interp(t, times, averaged[:, index])-p
            first_impact = t < 5.7
            stats[f'P{index+1}_{label_}'] = dict(samples=len(t), rmse_p_over_rho_g_h=np.sqrt(np.mean(error**2)),
                                               rmse_first_impact=np.sqrt(np.mean(error[first_impact]**2)),
                                               first_impact_peak_p_over_rho_g_h=p[first_impact].max())
            refs.extend(dict(gauge=index+1, reference=label_, t_star=x, p_star=y)
                        for x, y in zip(t, p, strict=True))
        sim = (times >= ts0) & (times < 5.7)
        stats[f'P{index+1}_DualSPHysics'] = dict(first_impact_peak_p_over_rho_g_h=averaged[sim, index].max(),
                                               peak_time_star=times[sim][np.argmax(averaged[sim, index])])
        axis.plot(times, averaged[:, index], label='DualSPHysics diaphragm')
        axis.plot(times, channels[:, index, len(MARRONE_OFFSETS)//2], color='#49788c', alpha=.5, lw=1,
                  label='DualSPHysics centre')
        axis.plot(lab_t, lab_p, '^', ms=3, label='Buchner experiment')
        axis.plot(ref_t, ref_p, '.', ms=2, color='#559640', label='Marrone H/dp=40')
        axis.set(title=f'P{index+1} ({MARRONE_GAUGES[index]*1000:g} mm)', xlim=(ts0, ts1))
    axes[0].legend(frameon=False, fontsize=7)
    axes[2].plot(times, pressure[:, 0], label='DualSPHysics bed corner')
    axes[2].axhline(2.3, ls='--', color='.3', label='Small-angle asymptotic peak')
    axes[2].set(title='P0 (tank corner)', xlim=(2, 4))
    axes[2].legend(frameon=False, fontsize=7)
    for axis in axes:
        axis.set(xlabel='Dimensionless time', ylabel='Pressure / (ρ₀ g H)')
    fig.savefig(root/'pressure-comparison.png', dpi=170)
    plt.close(fig)
    initial = (times >= 2.) & (times <= 4.)
    stats['P0_DualSPHysics'] = dict(peak_p_over_rho_g_h=pressure[initial, 0].max(),
                                   peak_time_star=times[initial][np.argmax(pressure[initial, 0])])
    (root/'pressure-summary.json').write_text(json.dumps(stats, indent=2)+'\n')
    write_rows(root/'pressure-references.csv', refs)
    write_rows(root/'pressure-trajectory.csv', [
        dict(t_star=t, P0=p[0], P1=a[0], P2=a[1], P3=a[2])
        for t, p, a in zip(times, pressure, averaged, strict=True)
    ])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('marrone_page', type=Path, help='Page 4 of the Marrone PDF rendered at 170 dpi')
    parser.add_argument('--bindir', type=Path, default=Path('../DualSPHysics/bin/linux'))
    args = parser.parse_args()
    compare(args.output.resolve(), args.bindir.resolve(), args.marrone_page)
