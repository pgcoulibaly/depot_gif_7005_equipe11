"""Sprint 4 : YOLOv8n et YOLO11n sur l'échantillon de Garba (graine 42), évalués comme au sprint 3.

Essais (liste dans config_sprint4.json ou --essais) :
- reference_100ep   : YOLOv8n préentraîné COCO, 512 px, 100 époques (la référence) ;
- reference_80ep    : le même modèle, évalué tel qu'il était à l'arrêt de Colab (époque 80) ;
- yolo11n_640_100ep : YOLO11n préentraîné COCO, images de 640 px (piste « résolution » des études), 100 époques ;
- *_tta             : un modèle déjà entraîné, évalué avec la test-time augmentation (sans réentraînement).
Chaque essai est évalué sur la validation (evaluer_complet.py du sprint 3) et noté dans resultats/resultats_sprint4.csv.
Un essai déjà noté est passé ; un entraînement coupé reprend depuis last.pt.
"""
import argparse
import datetime as dt
import json
import os
import shutil
import sys
from itertools import islice
from pathlib import Path

ICI = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--donnees", required=True)
ap.add_argument("--sortie", required=True)
ap.add_argument("--code3", required=True)
ap.add_argument("--essais", default=None)
A = ap.parse_args()
sys.path[:0] = [str(ICI), A.code3]

import pandas as pd
import torch
import ultralytics
from ultralytics import YOLO

from evaluer_complet import evaluer_complet
from evaluer_map import sans_nan
from metriques_seuil import apparier, compter

LOCAL, SORTIE = Path(A.donnees), Path(A.sortie)
RUNS, RES, POIDS, JOURNAL = (SORTIE / d for d in ("runs", "resultats", "poids", "journal"))
for d in (RUNS, RES, POIDS, JOURNAL):
    d.mkdir(parents=True, exist_ok=True)
CSV = RES / "resultats_sprint4.csv"
CONFIG = json.loads((ICI / "config_sprint4.json").read_text())
IMGSZ = 512
HP = dict(imgsz=IMGSZ, batch=32, optimizer="SGD", lr0=0.01, lrf=0.01, cos_lr=True, close_mosaic=10, fliplr=0.5,
          flipud=0.0, degrees=0.0, mixup=0.0, cache="disk", workers=min(8, os.cpu_count()), seed=42,
          deterministic=True, plots=False)

ESSAIS = {
    "reference_100ep": dict(technique="YOLOv8n"),
    "reference_80ep": dict(technique="YOLOv8n arrêté à 80 époques (limite de GPU de Colab)", base="reference_100ep"),
    "yolo11n_640_100ep": dict(technique="YOLO11n en 640 px", modele="yolo11n.pt", imgsz=640),
    # TTA : le modèle déjà entraîné, évalué sur l'image normale + miroir + deux échelles (sans réentraînement)
    "reference_80ep_tta": dict(technique="YOLOv8n, 80 époques + TTA", base="reference_100ep", tta=True),
    "reference_100ep_tta": dict(technique="YOLOv8n, 100 époques + TTA", base="reference_100ep", tta=True),
    "yolo11n_640_100ep_tta": dict(technique="YOLO11n en 640 px, 100 époques + TTA", base="yolo11n_640_100ep", tta=True),
}


def log(msg):
    ligne = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(ligne, flush=True)
    with open(JOURNAL / "journal_sprint4.txt", "a", encoding="utf-8") as f:
        f.write(ligne + "\n")


# --------------------------------------------------------------------------- entraînement et évaluation
def journal_epoque(tr):
    if tr.epoch + 1 <= tr.epochs:
        m = tr.metrics or {}
        log(f"  époque {tr.epoch + 1}/{tr.epochs} | mAP50 {m.get('metrics/mAP50(B)', 0):.4f} | "
            f"mAP50-95 {m.get('metrics/mAP50-95(B)', 0):.4f}")


def entrainer(nom, cfg, epochs):
    dossier = RUNS / nom
    last = dossier / "weights" / "last.pt"
    etat = "nouveau"
    if last.exists():
        etat = "terminé" if torch.load(last, map_location="cpu", weights_only=False).get("optimizer") is None else "reprise"
    log(f"Essai {nom} ({cfg['technique']}, {epochs} époques) : {etat}")
    if etat != "terminé":
        y = YOLO(str(last) if etat == "reprise" else cfg.get("modele", "yolov8n.pt"))
        y.add_callback("on_fit_epoch_end", journal_epoque)
        if etat == "reprise":
            y.train(resume=True)
        else:
            y.train(data=str(LOCAL / "data_echantillon.yaml"), project=str(RUNS), name=nom, exist_ok=True,
                    epochs=epochs, patience=epochs, **(HP | {"imgsz": cfg.get("imgsz", IMGSZ)}))
    return dossier


def predire(best, tta, imgsz):
    gt = json.loads((LOCAL / "annotations" / "instances_val.json").read_text())
    ids = {Path(im["file_name"]).name: im["id"] for im in gt["images"]}
    liste = Path("/content/liste_val.txt")                    # liste de chemins : Ultralytics ne charge pas tout en RAM
    liste.write_text("\n".join(str(LOCAL / im["file_name"]) for im in gt["images"]) + "\n")
    preds = []
    for r in best.predict(source=str(liste), stream=True, conf=0.001, iou=0.6, max_det=100, imgsz=imgsz,
                          augment=tta, verbose=False):
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            preds.append({"image_id": ids[Path(r.path).name], "category_id": int(c) + 1,
                          "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    return gt, preds


def evaluer(nom, cfg, dossier):
    tta = cfg.get("tta", False)
    best = YOLO(str(dossier / "weights" / "best.pt"))
    imgsz = cfg.get("imgsz") or ESSAIS.get(cfg.get("base"), {}).get("imgsz", IMGSZ)   # même taille qu'à l'entraînement
    gt, preds = predire(best, tta, imgsz)
    ev = evaluer_complet(gt, preds, nom, afficher=False)
    assert ev["controle_croise_ap50_ecart_max"] < 0.01
    (RES / f"{nom}_evaluation_val.json").write_text(json.dumps(sans_nan(ev), indent=2, ensure_ascii=False))
    flux = best.predict(source="/content/liste_val.txt", imgsz=imgsz, conf=0.25, augment=tta, verbose=False, stream=True)
    vit = pd.DataFrame([r.speed for r in islice(flux, 320)][20:]).mean()       # 300 images après 20 de chauffe
    res = pd.read_csv(dossier / "results.csv")
    fit = 0.1 * res["metrics/mAP50(B)"] + 0.9 * res["metrics/mAP50-95(B)"]  # critère d'Ultralytics pour best.pt
    d40 = ev["au_seuil"]["par_classe"]["D40"]
    tech = cfg["technique"] if "base" in cfg else f"{cfg['technique']}, {len(res)} époques"
    ligne = {"essai": nom, "technique": tech, "mAP50": ev["map50"], "mAP50_95": ev["map50_95"],
             **{f"AP50_{c}": ev["par_classe"][c]["ap50"] for c in ("D00", "D10", "D20", "D40")},
             "rappel_D40@0.25": d40["au_seuil_0.25"]["rappel"], "F1_opt": ev["au_seuil"]["global"]["f1_optimal"]["f1"],
             "inference_ms": float(vit["inference"]),
             "materiel": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
             "parametres_M": sum(p.numel() for p in best.model.parameters()) / 1e6,
             "epochs": len(res), "meilleure_epoque": int(res.loc[fit.idxmax(), "epoch"]),
             "heures_entrainement": float(res["time"].iloc[-1]) / 3600}
    tab = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame()
    tab = pd.concat([tab[tab["essai"] != nom] if len(tab) else tab, pd.DataFrame([ligne])], ignore_index=True)
    tab.round(4).to_csv(CSV, index=False)
    if not tta:
        shutil.copy(dossier / "weights" / "best.pt", POIDS / f"{nom}_best.pt")
        app = apparier(gt, preds)                              # piste « seuil plus bas pour D40 », sans réentraînement
        pd.DataFrame([{"seuil": s, **{k: compter(*app[4], s)[k] for k in ("precision", "rappel", "f1", "TP", "FP", "FN")}}
                      for s in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)]).to_csv(RES / f"{nom}_seuils_D40.csv", index=False)
    log(f"  {nom} : mAP50 {ev['map50']:.4f} | mAP50-95 {ev['map50_95']:.4f} | rappel D40 {ligne['rappel_D40@0.25']:.3f}")


if __name__ == "__main__":
    noms = A.essais.split(",") if A.essais else CONFIG["essais"]
    log(f"sprint4.py v6 | Ultralytics {ultralytics.__version__} | essais {noms}")
    for nom in noms:
        cfg = ESSAIS[nom]
        if CSV.exists() and nom in set(pd.read_csv(CSV)["essai"]):
            log(f"Essai {nom} déjà noté : passé")
            continue
        try:
            dossier = RUNS / cfg["base"] if "base" in cfg else entrainer(nom, cfg, CONFIG["epochs"])
            evaluer(nom, cfg, dossier)
        except Exception as e:                                 # un essai raté n'arrête pas la file
            log(f"ÉCHEC {nom} : {type(e).__name__} : {e}")
