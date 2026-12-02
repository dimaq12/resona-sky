"""SPEC_27 track C — official IceCat-1 (IceCube Gold/Bronze tracks) audit.
Pairs < 0.5/1/2°, 90 %-error-region overlaps, Gram spectrum (λ1, Φ, mp_rank gram=True, regularised rie_clean),
4FGL coincidences — all against 1000 RA scrambles (declination kept), for all / gold / SIGNAL ≥ 0.5.
Also: audit of the 20 close SIMBAD pairs from SPEC_25."""
import os, csv, json, sys
import numpy as np
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); FD = os.path.join(HERE, 'forensic'); CC = os.path.join(FD, 'catalog_cache')
NS = 1000


def sep(r1, d1, r2, d2):
    r1, d1, r2, d2 = map(np.radians, (r1, d1, r2, d2))
    return np.degrees(np.arccos(np.clip(np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2), -1, 1)))


def load():
    rows = list(csv.DictReader(open(os.path.join(CC, 'icecat1_tracks.tsv')), delimiter='\t'))
    E = []
    for r in rows:
        dec = float(r['DEC']); ra = float(r['RA'])
        era = 0.5 * (float(r['RA_ERR_PLUS']) + float(r['RA_ERR_MINUS'])) * np.cos(np.radians(dec))
        ede = 0.5 * (float(r['DEC_ERR_PLUS']) + float(r['DEC_ERR_MINUS']))
        E.append(dict(name=r['NAME'].strip('"'), ra=ra, dec=dec, r90=float(np.sqrt(max(era, 1e-3) * max(ede, 1e-3))),
                      type=r['I3TYPE'].strip('"'), signal=float(r['SIGNAL']), date=r['START'][:10]))
    return E


def stats_for(ra, de, r90, ra4, de4, ths=(1, 2, 5, 10)):
    D = sep(ra[:, None], de[:, None], ra[None], de[None]); iu = np.triu_indices(len(ra), 1)
    out = {('pair', t): int((D[iu] < t).sum()) for t in (0.5, 1, 2)}
    out['overlap90'] = int((D[iu] < (r90[:, None] + r90[None])[iu]).sum())
    for th in ths:
        G = np.exp(-D ** 2 / (2 * th ** 2)); ev = np.linalg.eigvalsh(G)
        out[('lam1', th)] = float(ev[-1]); out[('phi', th)] = float(ev.sum() ** 2 / (ev ** 2).sum())
    d4 = sep(ra[:, None], de[:, None], ra4[None], de4[None])
    out['n_assoc_4fgl'] = int((d4.min(1) < r90).sum())
    return out


_S = {}


def _job(seed):
    rng = np.random.default_rng(seed); ra = rng.uniform(0, 360, len(_S['de']))
    return stats_for(ra, _S['de'], _S['r90'], _S['ra4'], _S['de4'])


def main():
    from resona import cost, free
    E = load()
    f4 = {}
    for r in csv.DictReader(open(os.path.join(CC, 'fgl_simbad.csv'))):
        if r['ra'] and r['otype'] in ('BLL', 'Bla', 'QSO', 'AGN', 'Sy1', 'SyG', 'rG', 'Sy2'): f4.setdefault(r['fgl_id'], r)
    ra4 = np.array([float(r['ra']) for r in f4.values()]); de4 = np.array([float(r['dec']) for r in f4.values()])
    samples = {'все': E, 'gold': [e for e in E if 'gold' in e['type']], 'SIGNAL ≥ 0.5': [e for e in E if e['signal'] >= 0.5]}
    res = dict(n_total=len(E), n_blazar=len(ra4), samples={})
    for nm, S in samples.items():
        ra = np.array([e['ra'] for e in S]); de = np.array([e['dec'] for e in S]); r90 = np.array([e['r90'] for e in S])
        real = stats_for(ra, de, r90, ra4, de4)
        _S.update(de=de, r90=r90, ra4=ra4, de4=de4)
        with mp.get_context('fork').Pool(int(os.environ.get('NPROC', 8))) as pool:
            sims = pool.map(_job, range(NS))
        R = {}
        for k in real:
            v = np.array([s[k] for s in sims], float)
            hi = (np.sum(v >= real[k]) + 1) / (NS + 1); lo = (np.sum(v <= real[k]) + 1) / (NS + 1)
            R[str(k)] = dict(real=real[k], null_mean=float(v.mean()), null_sd=float(v.std()), p_high=float(hi), p_low=float(lo))
        # resona: mp_rank(gram=True) and REGULARISED rie_clean on the 2° Gram matrix
        D = sep(ra[:, None], de[:, None], ra[None], de[None]); G = np.exp(-D ** 2 / (2 * 2.0 ** 2))
        ev = np.sort(np.linalg.eigvalsh(G)); mpr = cost.mp_rank(G, probes=64, gram=True)
        eps = 1e-2 * ev.mean(); evr = np.sort(ev + eps); deff = ev.sum() ** 2 / (ev ** 2).sum(); q = min(0.9, deff / len(ev))
        try:
            xi = np.sort(free.rie_clean(evr / evr.mean(), q=q, loo=True)); xi1 = float(xi[-1])
        except Exception as e_:
            xi1 = float('nan')
        R['resona_2deg'] = dict(mp_rank_gram=list(mpr), phi_exact=float(deff), rie_eps=float(eps), rie_q=float(q), rie_xi1=xi1,
                                note='q = d_eff/N < 1 and G + εI: the MP lower edge is > 0, so the RIE denominator cannot vanish')
        res['samples'][nm] = dict(n=len(S), stats=R)
        print(f'== {nm}: n={len(S)}', flush=True)
        for k in ("('pair', 0.5)", "('pair', 1)", "('pair', 2)", 'overlap90', "('lam1', 1)", "('lam1', 2)", "('phi', 2)", 'n_assoc_4fgl'):
            r = R[k]; print(f'   {k:14s} real {r["real"]:8.2f} null {r["null_mean"]:8.2f}±{r["null_sd"]:.2f}  p_high {r["p_high"]:.3f} p_low {r["p_low"]:.3f}')
        print('   resona', R['resona_2deg'])
    # audit of the SPEC_25 SIMBAD close pairs
    sim = {}
    for r in csv.DictReader(open(os.path.join(CC, 'icecube_simbad.csv'))):
        if r['otype'] == 'ev': sim.setdefault(r['icecube_id'], (float(r['ra']), float(r['dec'])))
    names = list(sim); sra = np.array([sim[n][0] for n in names]); sde = np.array([sim[n][1] for n in names])
    D = sep(sra[:, None], sde[:, None], sra[None], sde[None]); iu = np.triu_indices(len(names), 1)
    ice = {e['name']: e for e in E}
    pairs = []
    for i, j in zip(*iu):
        if D[i, j] < 1.0:
            a, b = names[i], names[j]
            import re
            ka = 'IC' + (re.search(r'(\d{6}[A-Z])', a) or [None, '?'])[1] if re.search(r'(\d{6}[A-Z])', a) else '?'
            kb = 'IC' + (re.search(r'(\d{6}[A-Z])', b) or [None, '?'])[1] if re.search(r'(\d{6}[A-Z])', b) else '?'
            ia, ib = ice.get(ka), ice.get(kb)
            same_day = ka[2:8] == kb[2:8] and ka != 'IC?'
            row = dict(a=a, b=b, sep=float(D[i, j]), same_day=same_day, in_icecat=[ia is not None, ib is not None])
            if ia and ib:
                row['icecat_sep'] = float(sep(ia['ra'], ia['dec'], ib['ra'], ib['dec'])); row['r90'] = [ia['r90'], ib['r90']]
            pairs.append(row)
    res['simbad_pairs'] = pairs
    both = [p for p in pairs if all(p['in_icecat'])]
    print(f'SIMBAD pairs <1°: {len(pairs)}; same-day {sum(p["same_day"] for p in pairs)}; both members in IceCat-1: {len(both)}')
    for p in pairs: print('  ', p)
    json.dump(res, open(os.path.join(FD, 'spec27_icecat1.json'), 'w'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
