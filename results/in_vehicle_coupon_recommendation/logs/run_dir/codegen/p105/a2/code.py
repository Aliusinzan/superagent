import pandas as pd
import numpy as np

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # 1) binary indicators for weak slices
    out['weak_expiration_2h'] = (df['expiration'] == '2h').astype(int)
    out['weak_CarryAway_less1'] = (df['CarryAway'] == 'less1').astype(int)
    out['weak_coupon_Restaurant20_50'] = (df['coupon'] == 'Restaurant(20-50)').astype(int)
    out['weak_occupation_Student'] = (df['occupation'] == 'Student').astype(int)
    out['weak_time_7AM'] = (df['time'] == '7AM').astype(int)

    # 2) pairwise interaction indicators among coupon, expiration, CarryAway, occupation, time, age
    cols = ['coupon', 'expiration', 'CarryAway', 'occupation', 'time', 'age']
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c1, c2 = cols[i], cols[j]
            combo = df[c1].astype(str) + '_' + df[c2].astype(str)
            out[f'{c1}_{c2}_inter'] = combo.map(lambda s: hash(s) % 1000)

    # 3) per-row deterministic hash-based frequency proxies (row-local, no frame-wide stats)
    coupon_time = df['coupon'].astype(str) + '_' + df['time'].astype(str)
    carry_occ = df['CarryAway'].astype(str) + '_' + df['occupation'].astype(str)
    out['coupon_time_hash'] = coupon_time.map(lambda s: hash(s) % 1000)
    out['CarryAway_occupation_hash'] = carry_occ.map(lambda s: hash(s) % 1000)

    # 4) count of weak-slice conditions satisfied
    weak_cols = ['weak_expiration_2h', 'weak_CarryAway_less1', 'weak_coupon_Restaurant20_50',
                 'weak_occupation_Student', 'weak_time_7AM']
    out['weak_slice_count'] = out[weak_cols].sum(axis=1)

    return out