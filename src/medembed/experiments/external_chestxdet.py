"""Corrective, exploratory ChestX-Det evaluation of exactly replayed CheXpert heads.

The legacy directory is read-only. This run uses cached image embeddings, never
selects parameters on external labels, and verifies every replay on CheXpert
before any external prediction. Outputs: runs/chestxdet-corrected/.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import urllib.request

import numpy as np
from threadpoolctl import threadpool_limits

from ..paths import project_root
from . import robustness as robust
from .compare_peers import train_sgd
from .followup import resampled_ap, weights_by_patient
from ..core import (digest, initialization, load_cache, scores, shard_path,
                      with_bias, write_arrays, write_json)
from .peer_methods import lp_text

BASE = project_root()
ROOT = BASE / "runs/chestxdet-corrected"
LEGACY = BASE / "runs/chestxdet"
HF_REPO = "Lin-Mars/ChestX_Det"
HF_REVISION = "c1099ab1020d0970aa8c301b8e6addeefd5ca8a0"
ANNOTATION_URL = "https://raw.githubusercontent.com/Deepwise-AILab/ChestX-Det-Dataset/20bbed2aa62812f24f78ac0f6e674deb6286242c/ChestX_Det_test.json"
LABELS = ("Atelectasis", "Cardiomegaly", "Consolidation", "Effusion")
SOURCE_LABELS = ("Atelectasis", "Cardiomegaly", "Consolidation", "Pleural Effusion")
COLUMNS = (0, 1, 2, 4)
REGIMES = {"shared_validation": (100, "shared"), "total_budget": (80, "strict")}
SEED, REPLICATES, REPLAY_TOLERANCE = 731, 2000, 1e-10


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "MedEmbed-scientific-review/1.0"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.load(response)


def load_external_data():
    annotation_file = ROOT / "annotations.json"
    if annotation_file.exists():
        rows = json.loads(annotation_file.read_text())
    else:
        rows = fetch_json(ANNOTATION_URL)
        write_json(annotation_file, rows)
    names = [row["file_name"] for row in rows]
    if len(names) != 553 or len(set(names)) != 553:
        raise ValueError("The pinned annotations must contain 553 unique images")
    y = np.array([[int(label in row["syms"]) for label in LABELS] for row in rows])
    with np.load(LEGACY / "features.npz") as cached:
        np.testing.assert_array_equal(cached["image"], names)
        features = cached["x"].astype(float)
    with np.load(LEGACY / "predictions.npz") as cached:
        np.testing.assert_array_equal(cached["image"], names)
        np.testing.assert_array_equal(cached["y"], y)
    if features.shape != (553, 512) or not np.isfinite(features).all():
        raise ValueError("Invalid cached external representations")
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1, atol=2e-5, rtol=0)
    image_hashes = {name: sha(LEGACY / "images" / name) for name in names}
    # A local snapshot ties this corrective run to the cached image inputs. The
    # original extraction had no saved protocol; it is not retrospectively locked.
    write_json(ROOT / "image-manifest.json", {"images": image_hashes,
               "feature_file": "runs/chestxdet/features.npz", "feature_sha256": sha(LEGACY / "features.npz"),
               "extraction_provenance": "legacy cached features; original extraction protocol absent"})
    return with_bias(features), y, np.array(names)


def replay_lp_head(x_all, y_all, text_vectors, seed_pair, regime, checkpoint):
    """Only the support prefix enters LP fitting; the second seed initializes LP."""
    support = REGIMES[regime][0]
    if len(x_all) < 100 or len(y_all) != len(x_all):
        raise ValueError("Expected a complete 100-patient acquired group")
    _, initialization_seed = seed_pair
    x, y = x_all[:support, :-1], y_all[:support]
    head = np.empty((x_all.shape[1], y.shape[1]))
    for j in range(y.shape[1]):
        w, b = lp_text(x, y[:, j], text_vectors[j], initialization_seed, (checkpoint,))[checkpoint]
        head[:, j] = np.r_[w[1] - w[0], b[1] - b[0]]
    return head


def verify_replay(evaluation_x, heads, expected):
    actual = np.array([evaluation_x @ head for head in heads])
    if actual.shape != expected.shape:
        raise ValueError("Replay dimensions disagree with source predictions")
    np.testing.assert_allclose(actual, expected, atol=REPLAY_TOLERANCE, rtol=0)
    return float(np.max(np.abs(actual - expected)))


def read_cohort_features(args, config, cohorts, protocol):
    cache = args.cache / "robustness" / digest([protocol["source_manifest_sha256"], config, 8]) / "cpu"
    result = []
    for cohort in cohorts:
        blocks = []
        for offset in range(0, 100, 8):
            path = shard_path(cache, "train", cohort[offset:offset+8])
            with np.load(path) as saved:
                blocks.append(saved["x"])
        result.append(with_bias(np.concatenate(blocks)[:100].astype(float)))
    return result


def replay_heads():
    args = SimpleNamespace(full=BASE/"runs/full", cache=BASE/"runs/cache", image_batch=8,
                           device="cpu", root=BASE/"data/CheXpert-v1.0-small")
    config, manifest, cohorts, protocol = robust.design(args)
    data, short, _ = load_cache(args, config, manifest)
    tx, ty, patients = data["test"]
    tx = with_bias(tx)
    with np.load(BASE / "runs/peer-comparison/text.npz") as archive:
        text_vectors = archive["vectors"]
    features = read_cohort_features(args, config, cohorts, protocol)
    all_heads, checks, regimes = {}, {}, {}
    for regime, (support, prefix) in REGIMES.items():
        metadata = json.loads((BASE/f"runs/peer-comparison/{regime}-100.json").read_text())
        if metadata["support_patients_per_fit"] != support or metadata["acquired_patients_per_fit"] != (6553 if support == 100 else 100):
            raise ValueError("Source budget differs from the intended corrective protocol")
        heads = {"text_sgd": [], "lp_text": []}
        for ci, cohort in enumerate(cohorts):
            x = features[ci]; y = np.array([row["y"] for row in cohort[:100]])
            step = metadata["lp_selected_step"] if support == 100 else metadata["lp_selected_step"][ci]
            params = metadata["text_sgd_params"] if support == 100 else metadata["text_sgd_params"][ci]
            for seed_pair in protocol["fit_seeds"][ci]:
                bs, ins = seed_pair
                heads["lp_text"].append(replay_lp_head(x, y, text_vectors, seed_pair, regime, step))
                heads["text_sgd"].append(train_sgd(x[:support], y[:support],
                    initialization(short, ins)["text"], bs, params["rate"], params["l2"]))
        with np.load(BASE/f"runs/peer-comparison/{regime}-100.npz") as source:
            np.testing.assert_array_equal(ty, source["y"])
            np.testing.assert_array_equal(patients, source["patient"])
            checks[regime] = {m: verify_replay(tx, hs, source[m]) for m, hs in heads.items()}
        for method, key in (("text_sgd", "text"), ("lp_text", "lp")):
            all_heads[f"{prefix}_{key}"] = np.array(heads[method])
        regimes[regime] = {"support_patients": support, "tuning_patients": 6453 if support == 100 else 20,
            "lp_checkpoints": metadata["lp_selected_step"], "text_parameters": metadata["text_sgd_params"],
            "support_patient_sha256": [digest([row["patient"] for row in c[:support]]) for c in cohorts],
            "source_metadata_sha256": sha(BASE/f"runs/peer-comparison/{regime}-100.json"),
            "source_predictions_sha256": sha(BASE/f"runs/peer-comparison/{regime}-100.npz")}
        print("Source heads verified:", regime, checks[regime], flush=True)
    write_arrays(ROOT/"heads.npz", labels=np.array(manifest["labels"]), **all_heads)
    write_json(ROOT/"replay-verification.json", {"tolerance": REPLAY_TOLERANCE, "max_abs_errors": checks,
               "heads_per_method_and_regime": 72, "heads_sha256": sha(ROOT/"heads.npz")})
    return all_heads, config, regimes, protocol


def simultaneous_intervals(points, draws):
    points, draws = np.asarray(points), np.asarray(draws)
    if draws.shape[0] != len(points) or not np.isfinite(draws).all():
        raise ValueError("Invalid joint bootstrap draws")
    scales = draws.std(axis=1, ddof=1)
    if np.any(scales <= 0):
        raise ValueError("Degenerate external contrast")
    critical = float(np.quantile(np.max(np.abs((draws-points[:,None])/scales[:,None]), axis=0), .95))
    return np.column_stack((points-critical*scales, points+critical*scales)), critical


def summarize_predictions(y, predictions):
    weights = weights_by_patient(np.arange(len(y)), y)
    if len(weights) != REPLICATES+1:
        raise ValueError("Expected 2000 valid image bootstrap samples")
    cohort_weights = np.random.default_rng(SEED).multinomial(24, np.full(24, 1/24), size=REPLICATES)
    prediction_hash = sha(ROOT/"predictions.npz")
    ap = {}
    for key, logits in predictions.items():
        cache = ROOT/f"bootstrap-{key}.npz"
        if cache.exists():
            with np.load(cache) as saved:
                if saved["predictions_sha256"].item() == prediction_hash:
                    ap[key] = saved["ap"]
        if key not in ap:
            z = logits.reshape(24, 3, *y.shape)
            ap[key] = np.empty((24, REPLICATES+1, 4))
            for ci in range(24):
                ap[key][ci] = np.mean([resampled_ap(y, run, weights) for run in z[ci]], axis=0)
                if ci % 6 == 5:
                    print("Bootstrap:", key, ci+1, "/ 24", flush=True)
            write_arrays(cache, ap=ap[key], predictions_sha256=np.array(prediction_hash))
    summary, effects, points, draws = {}, {}, [], []
    for regime, (_, prefix) in REGIMES.items():
        text, lp = ap[f"{prefix}_text"], ap[f"{prefix}_lp"]
        effects[regime] = (text-lp).mean(axis=2)
        effect = effects[regime]
        point = float(effect[:,0].mean())
        draw = (effect[:,1:].T*cohort_weights).sum(axis=1)/24
        points.append(point); draws.append(draw)
        source = json.loads((BASE/f"runs/peer-comparison/{regime}-100.json").read_text())["results"]
        matched = {m: float(np.mean([source[m]["by_label"][label]["ap"] for label in SOURCE_LABELS]))
                   for m in ("text_sgd", "lp_text")}
        summary[regime] = {"delta_macro_ap": point, "ci_95": np.quantile(draw,[.025,.975]).tolist(),
            "by_cohort": effect[:,0].tolist(), "text_macro_ap": float(text[:,0].mean()),
            "lp_text_macro_ap": float(lp[:,0].mean()), "chexpert_delta": matched["text_sgd"]-matched["lp_text"],
            "by_label": {label: {"positive": int(y[:,j].sum()), "negative": int((y[:,j]==0).sum()),
                "text_ap": float(text[:,0,j].mean()), "lp_text_ap": float(lp[:,0,j].mean()),
                "delta_ap": float((text[:,0,j]-lp[:,0,j]).mean())} for j,label in enumerate(SOURCE_LABELS)}}
    diff = effects["shared_validation"]-effects["total_budget"]
    point = float(diff[:,0].mean()); draw = (diff[:,1:].T*cohort_weights).sum(axis=1)/24
    points.append(point); draws.append(draw)
    summary["difference_shared_minus_strict"] = {"delta_macro_ap": point,
        "ci_95": np.quantile(draw,[.025,.975]).tolist()}
    bands, critical = simultaneous_intervals(points, draws)
    for i,key in enumerate(("shared_validation","total_budget","difference_shared_minus_strict")):
        summary[key]["simultaneous_ci_95"] = bands[i].tolist()
    summary["inference"] = {"bootstrap_replicates": REPLICATES, "image_seed": 109, "cohort_seed": SEED,
        "family_size": 3, "simultaneous_critical_value": critical,
        "bootstrap_units": ["image", "training cohort"], "fixed_optimization_repeats": 3,
        "method": "paired max standardized bootstrap deviation; tuning not repeated",
        "scope": "corrective exploratory reanalysis of a previously evaluated external set",
        "patient_clustering": "identifiers unavailable; image independence is assumed"}
    write_arrays(ROOT/"contrasts-bootstrap.npz", points=np.array(points), draws=np.array(draws))
    return summary


def number(v, signed=False):
    return format(v, "+.4f" if signed else ".4f").replace(".",",").replace("-","−")


def write_report(summary):
    lines = ["# Внешняя оценка ChestX-Det после научного рецензирования", "",
        "Корректирующий исследовательский анализ на прежних 553 снимках. В исходном расчёте LP+text использовал неверный seed; в режиме 80/20 для него также ошибочно использовались все 100 обучающих пациентов. Старые результаты сохранены отдельно и не используются как корректные оценки схемы 80/20.", "",
        "Все 72 головы каждого метода и режима восстановлены по прежним параметрам и сверены с исходными прогнозами CheXpert с допуском 1e-10. Нового выбора гиперпараметров по внешним меткам нет. Исходный внешний протокол отсутствовал; новый протокол относится только к этому корректирующему анализу.", "",
        "| Режим | AP текста | AP LP+text | Δ macro-AP | Обычный 95% ДИ | Одновременный 95% ДИ |",
        "| --- | ---: | ---: | ---: | --- | --- |"]
    for regime, label in (("shared_validation","100 + 6 453"),("total_budget","80 + 20")):
        r=summary[regime]; interval=lambda key:"["+"; ".join(number(x,True) for x in r[key])+"]"
        lines.append(f"| {label} | {number(r['text_macro_ap'])} | {number(r['lp_text_macro_ap'])} | {number(r['delta_macro_ap'],True)} | {interval('ci_95')} | {interval('simultaneous_ci_95')} |")
    r=summary['difference_shared_minus_strict']
    lines += ["", "Разность эффектов режимов: "+number(r['delta_macro_ap'],True)+"; одновременный 95% ДИ ["+"; ".join(number(x,True) for x in r['simultaneous_ci_95'])+"].",
        "", "Одновременное покрытие относится к трём контрастам. Использованы общие 2 000 перевыборок снимков и обучающих групп; параметры и три порядка оптимизации фиксированы. Пациентские идентификаторы внешних снимков неизвестны, поэтому возможная зависимость снимков одного пациента не учтена.", "",
        "| Признак | Положительные / отрицательные | AP текста, общая валидация | AP LP, общая валидация | AP текста, 80/20 | AP LP, 80/20 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label in SOURCE_LABELS:
        a=summary['shared_validation']['by_label'][label];b=summary['total_budget']['by_label'][label]
        lines.append(f"| {label} | {a['positive']} / {a['negative']} | "+" | ".join(number(v) for v in [a['text_ap'],a['lp_text_ap'],b['text_ap'],b['lp_text_ap']])+" |")
    lines += ["", "Macro-AP усредняет AP четырёх общих признаков и отдельных голов, а не логиты ансамбля. Поклассовые оценки описательные. Различия локальной разметки и распространённости признаков ограничивают сравнение абсолютных AP с CheXpert.", ""]
    (ROOT/"report.md").write_text("\n".join(lines))


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/"completion.json").unlink(missing_ok=True)
    with threadpool_limits(limits=2):
        external_x, y, names = load_external_data()
        heads, config, regimes, source_protocol = replay_heads()
        protocol = {"revision": "scientific-review-correction-v1", "analysis_status": "corrective exploratory reanalysis",
            "prospective_preregistration": False, "original_external_protocol_present": False,
            "source_dataset": "ChestX-Det test", "images": len(names), "labels": list(SOURCE_LABELS),
            "dataset_labels": list(LABELS), "external_columns": list(COLUMNS),
            "annotation_url": ANNOTATION_URL, "annotation_sha256": sha(ROOT/"annotations.json"),
            "huggingface_repo": HF_REPO, "huggingface_revision": HF_REVISION,
            "feature_sha256": sha(LEGACY/"features.npz"), "image_manifest_sha256": sha(ROOT/"image-manifest.json"),
            "encoder": config["model"], "encoder_revision": config["revision"],
            "encoder_provenance": "inherited pinned model and legacy cached features; no original extraction manifest",
            "source_cohort_protocol_sha256": digest(source_protocol), "fit_seeds": source_protocol["fit_seeds"],
            "seed_roles": {"sgd_order": 0, "lp_initialization": 1}, "regimes": regimes,
            "heads_sha256": sha(ROOT/"heads.npz"), "replay_tolerance": REPLAY_TOLERANCE,
            "external_selection": "none; reuse original CheXpert-selected parameters",
            "bootstrap_replicates": REPLICATES, "family_size": 3,
            "contrast_order": ["shared_validation", "total_budget", "difference_shared_minus_strict"],
            "image_seed": 109, "cohort_seed": SEED, "bootstrap_unit": "image and training cohort",
            "code_sha256": {p: sha(BASE/p) for p in [
                "src/medembed/experiments/external_chestxdet.py",
                "src/medembed/experiments/peer_methods.py",
                "src/medembed/experiments/compare_peers.py",
                "src/medembed/experiments/followup.py",
            ]}}
        write_json(ROOT/"protocol.json", protocol)
        predictions = {key: np.array([external_x @ h[:,COLUMNS] for h in hs]) for key,hs in heads.items()}
        write_arrays(ROOT/"predictions.npz", y=y, image=names, protocol_sha256=np.array(digest(protocol)), **predictions)
        summary=summarize_predictions(y,predictions)
        write_json(ROOT/"metrics.json",summary);write_report(summary)
        outputs=["protocol.json","heads.npz","predictions.npz","metrics.json","replay-verification.json",
                 "contrasts-bootstrap.npz","annotations.json","image-manifest.json"]
        write_json(ROOT/"completion.json",{"status":"complete","output_sha256":{f:sha(ROOT/f) for f in outputs}})
        print(json.dumps({k: summary[k] for k in ['shared_validation','total_budget','difference_shared_minus_strict']},indent=2),flush=True)


if __name__=="__main__":
    main()
