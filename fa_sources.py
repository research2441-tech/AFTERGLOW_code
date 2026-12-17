"""Sources of false surgical referrals of AFTERGLOW at two thresholds.

A false referral is an alarm while the true AOI is below theta_fa. Each is
attributed to the eye's simulated benign change: subthreshold haze, peripheral
reproliferation, both, neither, or an early alarm in an eye that later develops VAO.
Usage: python fa_sources.py RESULTS_DIR
"""
import sys, glob, pickle, json
import numpy as np
import analyze as A
import cohort as C


def main(out):
    counts, haze_share = {}, []
    for f in sorted(glob.glob(f'{out}/run_s*.pkl')):
        res = pickle.load(open(f, 'rb'))
        co = res['cohorts']['test']
        stable = co['op'] & ~co['vao']
        haze_share.append(float(co['haze'][stable].mean()))
        for c in (400.0, 2500.0):
            det, tt = A.ag_config(res, c=c)
            for e, o in det.items():
                tab = tt[e]
                for a in o['alarms']:
                    j = np.searchsorted(tab['t'], a)
                    if tab['aoi'][j] >= C.THETA_FA:
                        continue
                    if co['vao'][e]:
                        k = 'vao'
                    elif co['haze'][e]:
                        k = 'haze'
                    elif co['benign'][e]:
                        k = 'periph'
                    else:
                        k = 'none'
                    d = counts.setdefault(str(int(c)), {})
                    d[k] = d.get(k, 0) + 1
    R = {'counts': counts, 'haze_share_stable': float(np.mean(haze_share))}
    json.dump(R, open(f'{out}/fa_sources.json', 'w'), indent=1)
    print(R)


if __name__ == '__main__':
    main(sys.argv[1])
