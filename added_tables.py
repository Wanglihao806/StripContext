"""Recount the initialization and area tables from saved counts; no model execution."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import csv
import json
import math

ROOT = Path(__file__).resolve().parent
DATASETS = ('KSDD2', 'KSDD1', 'DeepCrack', 'MSD', 'AITEX')
MODELS = ('FSD_StripContextRandomInit', 'FSD_StripContext')
KEYS = ('IoU', 'Dice', 'P', 'R', 'smallR', 'normal_FP_images')


def checked_equal(actual, saved):
    if not math.isclose(actual, saved, rel_tol=1e-12, abs_tol=1e-14):
        raise ValueError(f'Saved and recounted values differ: {actual} != {saved}')


def generate(write):
    data = json.loads((ROOT / 'results/initialization/complete_round.json').read_text('utf8'))
    values = {}
    for model in MODELS:
        rows = [r for r in data['results'] if r['job']['model'] == model]
        if len(rows) != 4 or len({r['job']['seed'] for r in rows}) != 4:
            raise ValueError('Initialization requires four distinct seeds per model')
        values[model] = {}
        for row in rows:
            pi = row['per_image']
            tp, fp, fn = [sum(x[k] for x in pi) for k in ('tp', 'fp', 'fn')]
            small = [x for x in pi if 0 < x['tp'] + x['fn'] < 872]
            metrics = dict(IoU=tp/(tp+fp+fn), Dice=2*tp/(2*tp+fp+fn), P=tp/(tp+fp),
                           R=tp/(tp+fn), smallR=sum(x['tp'] for x in small)/sum(x['tp']+x['fn'] for x in small),
                           normal_FP_images=sum(x['tp']+x['fn']==0 and x['fp']>0 for x in pi))
            for key in KEYS:
                checked_equal(metrics[key], row['metrics'][key])
            values[model][row['job']['seed']] = metrics
    if values[MODELS[0]].keys() != values[MODELS[1]].keys():
        raise ValueError('Initialization seeds do not match')
    rows = []
    for model in MODELS:
        cells = []
        for key in KEYS:
            scale = 1 if key == 'normal_FP_images' else 100
            xs = [scale * v[key] for v in values[model].values()]
            cells.append(f'{mean(xs):.2f} ± {stdev(xs):.2f}')
        rows.append([model, *cells])
    write('table7', ['model', *KEYS], rows)
    write('initialization_per_seed', ['model', 'seed', *KEYS],
          [[model, seed, *[metrics[k] for k in KEYS]] for model in MODELS for seed, metrics in values[model].items()])
    paired = []
    for key in KEYS:
        scale = 1 if key == 'normal_FP_images' else 100
        ds = [scale*(values[MODELS[1]][seed][key]-values[MODELS[0]][seed][key]) for seed in values[MODELS[0]]]
        paired.append([key, 4, mean(ds), stdev(ds), sum(d>0 for d in ds), 'count' if scale==1 else 'pp'])
    write('initialization_paired_differences', ['metric', 'n', 'zero_minus_default_mean', 'sample_SD', 'positive_differences', 'unit'], paired)

    area = json.loads((ROOT / 'results/area/analysis.json').read_text('utf8'))
    groups = defaultdict(list)
    for row in area['paired']:
        matching = {x['model']: x for x in area['per_seed'] if all(x[k] == row[k] for k in ('dataset', 'area_group', 'seed'))}
        if set(matching) != {'FastSDNet', 'FSD_StripContext'}:
            raise ValueError('Area analysis has an incomplete or unknown model pair')
        for key in ('IoU', 'recall'):
            scores = {m: x['tp']/(x['tp']+x['fn']+(x['fp'] if key=='IoU' else 0)) for m, x in matching.items()}
            delta = scores['FSD_StripContext'] - scores['FastSDNet']
            checked_equal(delta, row[key+'_difference'])
            groups[row['dataset'], row['area_group'], key].append(100*delta)
    rows = []
    for ds in DATASETS:
        cells = []
        for group in ('lower_quartile', 'middle_half', 'upper_quartile'):
            for metric in ('IoU', 'recall'):
                xs = groups[ds, group, metric]
                expected_n = 4 if ds=='KSDD2' else 6 if ds=='DeepCrack' else 3
                if len(xs) != expected_n:
                    raise ValueError(f'Unexpected repeat count: {ds} {group} {metric}')
                cells.append(f'{mean(xs):+.2f} ± {stdev(xs):.2f}')
        rows.append([ds, *cells])
    write('table10', ['dataset', 'lower_delta_IoU_pp', 'lower_delta_R_pp', 'middle_delta_IoU_pp', 'middle_delta_R_pp', 'upper_delta_IoU_pp', 'upper_delta_R_pp'], rows)

    with (ROOT / 'results/initialization/validation_curves.csv').open(encoding='utf-8-sig', newline='') as f:
        curves = list(csv.DictReader(f))
    rows = []
    for init in ('zero', 'random'):
        for seed in sorted({r['seed'] for r in curves}):
            xs = [100*float(r['val_IoU']) for r in curves if r['initialization']==init and r['seed']==seed and int(r['epoch'])<=20]
            if len(xs) != 20:
                raise ValueError('Early-validation summary requires exactly 20 epochs per run')
            rows.append([init, seed, mean(xs)])
    write('initialization_early_validation', ['initialization', 'seed', 'first20_mean_validation_IoU_percent'], rows)
