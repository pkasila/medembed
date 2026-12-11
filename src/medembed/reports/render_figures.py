"""Render publication figures from saved results, without training or resampling.

Run: medembed report figures
PDF files are embedded in the coursework; PNG files are inspection previews.
The manifest records source hashes and the exact plotted numerical values.
"""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, FixedLocator
import numpy as np

from ..paths import project_root
from .examples import (
    ANNOTATIONS, MANIFEST, PREDICTIONS, PROTOCOL, chestxdet_panels, load_examples,
)

ROOT = project_root()
OUT = ROOT / "runs/coursework-figures"
WIDTH = 6.69  # 170 mm, matching the document's text block.
COLORS = {"text": "#007C83", "random": "#596579", "zero": "#94602F",
          "permuted_text": "#B05029", "text_descriptive": "#86619A",
          "zero_shot": "#94602F"}
METHODS = {"text": "Текстовая", "random": "Случайная",
           "permuted_text": "Перестановка", "text_descriptive": "Развёрнутый текст",
           "zero_shot": "Без обучения"}
LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
RUSSIAN = ["Ателектаз", "Кардиомегалия", "Консолидация", "Отёк", "Плевральный выпот"]
SOURCES = {}
FIGURES = []


def read_source(relative):
    raw = (ROOT / relative).read_bytes()
    SOURCES[relative] = hashlib.sha256(raw).hexdigest()
    return raw


def load(relative):
    return json.loads(read_source(relative))


def num(value, digits=3, signed=False):
    return format(value, f"{'+' if signed else ''}.{digits}f").replace(".", ",").replace("-", "−")


def decimals(ax, axis="y", digits=2):
    getattr(ax, f"{axis}axis").set_major_formatter(FuncFormatter(lambda x, _: num(x, digits)))


def clean(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axis, color="#DEE3E7", linewidth=.6)
    ax.set_axisbelow(True)


def save(fig, name, sources, data=None):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=180)
    plt.close(fig)
    hashes = {suffix: hashlib.sha256((OUT / f"{name}.{suffix}").read_bytes()).hexdigest()
              for suffix in ("pdf", "png")}
    FIGURES.append({"name": name, "sources": sources, "data": data, "output_sha256": hashes})
    print(name, flush=True)


def study_design():
    fig, ax = plt.subplots(figsize=(WIDTH, 4.1))
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99)
    ax.set(xlim=(0, 10), ylim=(0, 7.9)); ax.axis("off")

    def box(x, y, w, h, text, color="#F0F5F6"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                   facecolor=color, edgecolor="#839398", linewidth=.8))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=9.5, linespacing=1.35)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                                    mutation_scale=10, color="#54656C", linewidth=.9))

    box(.15, 6.65, 9.7, .85, "CheXpert: разделение по пациентам; фронтальные снимки")
    box(.15, 4.95, 4.55, 1.05, "Обучение\n500 / 2 000 / 5 000 пациентов")
    box(5.3, 4.95, 4.55, 1.05, "Внутренняя валидация\n6 453 пациента; выбор настроек")
    arrow((2.45, 6.65), (2.45, 6.0)); arrow((7.55, 6.65), (7.55, 6.0))
    box(.15, 3.0, 4.55, 1.25, "Фиксированный BiomedCLIP\nВизуальные представления\nи текстовые прототипы")
    box(5.3, 3.0, 4.55, 1.25, "Линейный классификатор\nТекстовый / случайный старт\nОбщие мини-пакеты и маска меток")
    arrow((2.45, 4.95), (2.45, 4.25)); arrow((4.7, 3.62), (5.3, 3.62))
    arrow((7.55, 4.95), (7.55, 4.25))
    box(.15, 1.25, 9.7, .95, "Экспертная оценка: 202 снимка 200 пациентов\nРазность macro-AP; парный бутстреп по пациентам", "#E5F1F0")
    arrow((7.55, 3.0), (7.55, 2.2))
    ax.text(5, .4, "Дополнительные проверки: 24 группы; бюджеты 50–500; ChestX-Det",
            ha="center", va="center", fontsize=9.5)
    save(fig, "study-design", ["runs/full/metrics.json", "runs/robustness/protocol.json"],
         {"expert_images": 202, "expert_patients": 200, "validation_patients": 6453})


def label_coverage():
    source = "runs/strengthened/raw-label-counts.json"
    d = load(source)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.5), sharey=True)
    fig.subplots_adjust(left=.255, right=.98, bottom=.28, top=.88, wspace=.12)
    statuses = [("positive", "Положительные", COLORS["text"]),
                ("negative", "Отрицательные", COLORS["random"]),
                ("blank", "Пустые", "#DFE4E7"),
                ("uncertain", "Неопределённые", "#CBA969")]
    values = {}
    for ax, split, title in zip(axes, ("train", "validation"), ("Обучающий пул", "Внутренняя валидация")):
        rows = np.array([[d[split][label][s] for s, _, _ in statuses] for label in LABELS])
        shares = rows / rows.sum(axis=1, keepdims=True) * 100
        values[split] = {"counts": rows.tolist(), "percent": shares.tolist()}
        left = np.zeros(5)
        for i, (_, label, color) in enumerate(statuses):
            ax.barh(np.arange(5), shares[:, i], left=left, color=color, height=.65,
                    edgecolor="white", linewidth=.5, label=label)
            left += shares[:, i]
        ax.set(title=title, xlim=(0, 100), xticks=[0, 50, 100], xlabel="Доля меток, %")
        ax.set_yticks(range(5), RUSSIAN); clean(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.55, -.005))
    save(fig, "label-coverage", [source], values)


def main_budget():
    source = "runs/full/metrics.json"
    d = load(source)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.25))
    fig.subplots_adjust(left=.12, right=.98, top=.96, bottom=.33)
    sizes = [500, 2000, 5000]; values = {}
    for method, marker in [("text", "s"), ("random", "o"), ("permuted_text", "^"), ("text_descriptive", "D")]:
        v = [[r["macro_ap"] for r in d["results"] if r.get("size") == n and r.get("epoch") == 5
              and r["method"] == method] for n in sizes]
        means = np.mean(v, axis=1)
        ax.plot(sizes, means, marker=marker, color=COLORS[method], label=METHODS[method])
        values[method] = {"by_seed": v, "mean": means.tolist()}
    baseline = next(r["macro_ap"] for r in d["results"] if r["method"] == "zero_shot")
    ax.axhline(baseline, color=COLORS["zero_shot"], linestyle="--", label="Без обучения")
    ax.set(xlabel="Обучающие пациенты", ylabel="Средняя macro-AP", xticks=sizes, ylim=(.53, .625))
    ax.set_xticklabels(["500", "2 000", "5 000"]); decimals(ax); clean(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
    save(fig, "main-budget", [source], {"sizes": sizes, "methods": values, "zero_shot": baseline})


def per_finding():
    source = "runs/full/metrics.json"
    d = load(source)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.5), sharey=True)
    fig.subplots_adjust(left=.255, right=.98, bottom=.22, top=.9, wspace=.15)
    values = {}
    for ax, metric in zip(axes, ["ap", "auroc"]):
        values[metric] = {}
        for method, marker, offset in [("text", "s", -.18), ("random", "o", 0), ("zero_shot", "^", .18)]:
            rows = [r for r in d["results"] if r["method"] == method and
                    (method == "zero_shot" or (r.get("size") == 500 and r.get("epoch") == 5))]
            v = [float(np.mean([r["classes"][label][metric] for r in rows])) for label in LABELS]
            values[metric][method] = v
            ax.scatter(v, np.arange(5)+offset, marker=marker, color=COLORS[method], s=32,
                       label=METHODS[method], zorder=3)
        ax.set(title=metric.upper(), xlabel="Значение метрики", xlim=(.35, .9), xticks=[.4,.6,.8])
        ax.set_yticks(range(5), RUSSIAN); clean(ax, "x"); decimals(ax, "x", 1)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    save(fig, "per-finding", [source], values)


def step_curve():
    source = "runs/fixed-steps/metrics.json"
    d = load(source)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.15), sharey=True)
    fig.subplots_adjust(left=.11, right=.98, bottom=.31, top=.88, wspace=.12)
    data = []
    for ax, size in zip(axes, [500, 2000, 5000]):
        for method, marker in [("text", "s"), ("random", "o"), ("permuted_text", "^")]:
            v = [np.mean([r["macro_ap"] for r in d["runs"] if r["size"] == size and
                          r["method"] == method and r["step"] == step]) for step in d["steps"]]
            ax.plot(d["steps"], v, marker=marker, color=COLORS[method], label=METHODS[method])
            data.append({"patients": size, "method": method, "mean": v})
        ax.set_xscale("symlog", linthresh=8)
        ax.set(title=f"{size:,}".replace(",", " ")+" пациентов", xticks=d["steps"], ylim=(.25,.625))
        ax.set_xticklabels(d["steps"]); ax.xaxis.set_minor_locator(FixedLocator([])); clean(ax); decimals(ax)
    axes[0].set_ylabel("Средняя macro-AP")
    fig.supxlabel("Обновления SGD (симметричная логарифмическая шкала)", y=.15, fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    save(fig, "step-curve", [source], {"steps": d["steps"], "curves": data})


def cohort_effects():
    source = "runs/robustness/metrics.json"
    d = load(source)["results"]["5"]["contrasts"]
    order = np.argsort(d["random"]["by_cohort"])
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    fig.subplots_adjust(left=.13, right=.98, bottom=.3, top=.96)
    ax.axhline(0, color="#67737B", linewidth=.9)
    for method, marker, label in [("random", "o", "Текстовый − случайный"), ("zero", "^", "Текстовый − нулевой")]:
        ax.scatter(np.arange(1,25), np.array(d[method]["by_cohort"])[order], marker=marker,
                   color=COLORS[method], label=label, s=23)
    ax.set(xlabel="Группы по возрастанию эффекта относительно случайного старта",
           ylabel="Разность macro-AP", xticks=[1,6,12,18,24]); clean(ax); decimals(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9)
    save(fig, "cohort-effects", [source], {m: d[m]["by_cohort"] for m in ("random", "zero")})


def grid(name, source):
    d = load(source); cells = d["cells"]
    budgets = sorted({c["patients"] for c in cells}); steps = sorted({c["steps"] for c in cells})
    by_key = {(c["patients"], c["steps"]): c for c in cells}
    points = np.array([[by_key[b,s]["delta_macro_ap"] for s in steps] for b in budgets])
    fig, ax = plt.subplots(figsize=(WIDTH, 1.45+.39*len(budgets)))
    fig.subplots_adjust(left=.14, right=.85, bottom=.23, top=.96)
    limit = .10  # shared scale for the original and refinement grids.
    im = ax.imshow(points, cmap="BrBG", vmin=-limit, vmax=limit, aspect="auto")
    for (i,j), value in np.ndenumerate(points):
        supported = by_key[budgets[i],steps[j]]["simultaneous_ci_95"][0] > 0
        ax.text(j, i, num(value, 3, True)+( " *" if supported else ""), ha="center", va="center",
                fontsize=9, color="white" if abs(value)>.065 else "#182126")
    ax.set(xticks=range(len(steps)), xticklabels=steps, yticks=range(len(budgets)),
           yticklabels=budgets, xlabel="Обновления SGD", ylabel="Обучающие пациенты")
    cax = fig.add_axes([.88, .25, .025, .65])
    cb = fig.colorbar(im, cax=cax); cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:num(x,2)))
    cb.set_label("Δ macro-AP", fontsize=9)
    save(fig, name, [source], {"budgets": budgets, "steps": steps,
                             "values": points.tolist(), "cells": cells})


def label_policy():
    source = "runs/strengthened/sensitivity.json"
    d = load(source)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=.12, right=.98, bottom=.3, top=.85, wspace=.12)
    data = []
    for ax, policy, title in zip(axes, ["explicit_only", "blank_zero_u_ignore"],
                                ["Явные метки", "Пустые как отрицательные"]):
        for budget, color, marker in zip([50,100,250,500], ["#007C83", "#596579", "#94602F", "#86619A"], ["o","s","^","D"]):
            rows = sorted([r for r in d if r["policy"] == policy and r["budget"] == budget], key=lambda r:r["step"])
            assert len(rows) == 5
            ax.plot([r["step"] for r in rows], [r["delta"] for r in rows], color=color, marker=marker, label=str(budget))
            data.extend(rows)
        ax.axhline(0, color="#67737B", linewidth=.8)
        ax.set_xscale("log", base=2); ax.set(title=title, xticks=[8,40,160,320])
        ax.set_xticklabels([8,40,160,320]); ax.xaxis.set_minor_locator(FixedLocator([])); clean(ax); decimals(ax)
    axes[0].set_ylabel("Δ macro-AP: текстовый − нулевой")
    fig.supxlabel("Обновления SGD (логарифмическая шкала)", y=.15, fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
               title="Обучающие пациенты", title_fontsize=9)
    save(fig, "label-policy", [source], data)


def peer_budget():
    source = "runs/peer-comparison/uncertainty.json"
    d = load(source)["cells"]
    fig, axes = plt.subplots(1,2,figsize=(WIDTH,3.1),sharey=True)
    fig.subplots_adjust(left=.13,right=.98,bottom=.24,top=.84,wspace=.13)
    values = []
    for ax, regime, title, color in zip(axes,["shared_validation","total_budget"],
             ["Общая валидация: 6 453", "Полный лимит N"],[COLORS["text"], COLORS["zero"]]):
        rows = sorted([r for r in d if r["regime"]==regime and r["reference"]=="lp_text"],key=lambda r:r["budget"])
        x = np.arange(len(rows)); p=np.array([r["delta"] for r in rows]); ci=np.array([r["simultaneous_ci_95"] for r in rows])
        ax.errorbar(x,p,yerr=np.stack([p-ci[:,0],ci[:,1]-p]),fmt="o",color=color,capsize=3)
        ax.axhline(0,color="#67737B",linewidth=.8)
        ax.set(title=title,xticks=x,xticklabels=[r["budget"] for r in rows],xlabel="Пациенты N",xlim=(-.4,3.4))
        decimals(ax); clean(ax); values.extend(rows)
    axes[0].set_ylabel("Δ macro-AP: текстовый SGD − LP+text")
    save(fig,"peer-budget",[source],values)


def factor_effects():
    source="runs/selection-factorial/uncertainty.json"
    d=load(source)["contrasts"]
    fig,axes=plt.subplots(1,3,figsize=(WIDTH,3.15),sharey=True)
    fig.subplots_adjust(left=.13,right=.98,bottom=.25,top=.81,wspace=.1)
    values=[]
    for ax,factor,title in zip(axes,["train","validation","criterion"],
                              ["Обучение\n100 % − 80 %", "Валидация\n6 453 − малая", "Критерий\nBCE − AP"]):
        rows=sorted([r for r in d if r["contrast"]==factor and r["endpoint"]=="text_sgd_minus_lp_text"],key=lambda r:r["budget"])
        p=np.array([r["estimate"] for r in rows]);ci=np.array([r["simultaneous_ci_95"] for r in rows]); x=np.arange(4)
        ax.errorbar(x,p,yerr=np.stack([p-ci[:,0],ci[:,1]-p]),fmt="o",color=COLORS["text"],capsize=3)
        ax.axhline(0,color="#67737B",linewidth=.8)
        ax.set(title=title,xticks=x,xticklabels=[r["budget"] for r in rows],xlim=(-.5,3.5))
        decimals(ax);clean(ax);values.extend(rows)
    axes[0].set_ylabel("Изменение разности macro-AP")
    fig.supxlabel("Опорный бюджет B",y=.07,fontsize=10)
    save(fig,"factor-effects",[source],values)


def external():
    source="runs/chestxdet-corrected/metrics.json";d=load(source)
    fig,ax=plt.subplots(figsize=(WIDTH,2.4))
    fig.subplots_adjust(left=.32,right=.97,bottom=.29,top=.92)
    values=[]
    for y,regime,color in [(1,"shared_validation",COLORS["text"]),(0,"total_budget",COLORS["zero"])]:
        r=d[regime];p=r["delta_macro_ap"];lo,hi=r["simultaneous_ci_95"]
        ax.errorbar(p,y,xerr=[[p-lo],[hi-p]],fmt="o",color=color,capsize=5,markersize=6)
        ax.annotate(f"{num(p,4,True)} [{num(lo,4,True)}; {num(hi,4,True)}]",(p,y),
                    xytext=(0,14),textcoords="offset points",ha="center",fontsize=9)
        values.append({"regime":regime,"delta":p,"simultaneous_ci_95":[lo,hi]})
    ax.axvline(0,color="#67737B",linewidth=.8)
    ax.set(yticks=[0,1],yticklabels=["80 обучающих\nи 20 настройочных","100 обучающих\nи общая валидация"],
           ylim=(-.5,1.65),xlim=(-.005,.095),xlabel="Δ macro-AP: текстовый SGD − LP+text-Bin")
    decimals(ax,"x");clean(ax,"x");ax.tick_params(axis="y",length=0)
    save(fig,"external-effects",[source],values)


def finetuning_design():
    source="runs/encoder-finetuning/protocol.json";protocol=load(source)
    fig,ax=plt.subplots(figsize=(WIDTH,3.4))
    fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99)
    ax.set(xlim=(0,10),ylim=(0,6));ax.axis("off")
    def box(x,y,w,h,text,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.07",facecolor=color,edgecolor="#839398",linewidth=.8))
        ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=9,linespacing=1.3)
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=10,color="#54656C",linewidth=.9))
    box(.2,4.5,9.6,.9,"Снимок → подготовка входа → первые 11 блоков ViT\nПараметры фиксированы; токены сохраняются на диске","#F0F5F6")
    box(.2,2.7,4.4,1.1,"Фиксированный энкодер\nПоследний блок не изменяется","#F0F5F6")
    box(5.4,2.7,4.4,1.1,"Частичная тонкая настройка\nПоследний блок обучается","#DCEFED")
    arrow((2.4,4.5),(2.4,3.8));arrow((7.6,4.5),(7.6,3.8))
    box(.2,1.1,4.4,.9,"Фиксированные нормализация\nи визуальная проекция","#F0F5F6")
    box(5.4,1.1,4.4,.9,"Фиксированные нормализация\nи визуальная проекция","#F0F5F6")
    arrow((2.4,2.7),(2.4,2));arrow((7.6,2.7),(7.6,2))
    ax.text(5,.35,"В каждой ветви: обучаемый классификатор, текстовый / случайный старт\nТекстовый энкодер фиксирован во всех четырёх вариантах",ha="center",va="center",fontsize=9)
    save(fig,"finetuning-design",[source],{"trainable_encoder":protocol["trainable_encoder"],"methods":protocol["methods"],"microbatch":protocol["microbatch"]})


def finetuning_curves():
    source="runs/encoder-finetuning/metrics.json";metrics=load(source)
    fig,ax=plt.subplots(figsize=(WIDTH,3.5));fig.subplots_adjust(left=.13,right=.97,bottom=.3,top=.96)
    values={};sources=[source]
    for method in ["frozen_random","frozen_text","partial_random","partial_text"]:
        choice=metrics["selected"][method];seeds=[]
        for seed in [17,29,43]:
            path=f'runs/encoder-finetuning/candidates/{method}-lr{choice["rate"]:g}-seed{seed}/complete.json'
            record=load(path);sources.append(path);seeds.append(record["history"])
        y=np.array([[r["macro_ap"] for r in seed] for seed in seeds]);x=[1,5,10]
        text=method.endswith("text");partial=method.startswith("partial")
        color=COLORS["text" if text else "random"];style="-" if partial else "--"
        label=("Частичная" if partial else "Фиксированный")+", "+("текст" if text else "случайный")
        for row in y:ax.plot(x,row,color=color,linestyle=style,alpha=.25,linewidth=.7)
        ax.plot(x,y.mean(axis=0),color=color,linestyle=style,label=label,linewidth=1.7)
        i=x.index(choice["epoch"]);ax.scatter(x[i],y.mean(axis=0)[i],color=color,s=35,marker="D",zorder=5)
        values[method]={"choice":choice,"seeds":seeds}
    ax.set(xlabel="Эпоха",ylabel="Валидационная macro-AP",xticks=[1,5,10]);clean(ax);decimals(ax,digits=3)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.23),ncol=2,frameon=False,fontsize=9)
    save(fig,"finetuning-curves",sources,values)


def finetuning_effects():
    source="runs/encoder-finetuning/uncertainty.json";records=load(source)["contrasts"]
    fig,axes=plt.subplots(1,2,figsize=(WIDTH,3.4),sharey=True)
    fig.subplots_adjust(left=.32,right=.98,bottom=.24,top=.86,wspace=.2)
    labels=["Дообучение при\nтекстовом старте","Дообучение при\nслучайном старте","Текст − случайный\nпри дообучении","Взаимодействие"]
    limits=[v for row in records for v in row["simultaneous_ci_95"]]+[0]
    span=max(limits)-min(limits);pad=max(.005,span*.08)
    for ax,dataset,title in zip(axes,["expert","external"],["CheXpert","ChestX-Det"]):
        rows=[r for r in records if r["dataset"]==dataset]
        for i,row in enumerate(rows):
            p=row["estimate"];lo,hi=row["simultaneous_ci_95"]
            ax.errorbar(p,3-i,xerr=[[p-lo],[hi-p]],fmt="o",color=COLORS["text" if i!=1 else "random"],capsize=3)
        ax.axvline(0,color="#67737B",linewidth=.8)
        ax.set(title=title,xlim=(min(limits)-pad,max(limits)+pad),ylim=(-.5,3.5),xlabel="Δ macro-AP")
        clean(ax,"x");decimals(ax,"x");ax.tick_params(axis="y",length=0)
        ax.set_yticks([3,2,1,0],labels)
    save(fig,"finetuning-effects",[source],records)


def example_figures():
    expert_cases, cases, image_paths = load_examples(ROOT / "runs")
    experiment_sources = [f"runs/{name}" for name in (MANIFEST, PREDICTIONS, PROTOCOL)]
    expert_sources = experiment_sources + [example["path"] for example in expert_cases]
    external_sources = experiment_sources + [f"runs/{ANNOTATIONS}"] + image_paths
    for source in dict.fromkeys(expert_sources + external_sources):
        read_source(source)

    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.0),
                             gridspec_kw={"width_ratios": [1, 1, 2.05]})
    fig.subplots_adjust(left=.02, right=.99, bottom=.025, top=.91, wspace=.20, hspace=.20)
    for ax, heading in zip(axes[0, :2], ("Область входа модели", "Вход 224 × 224"), strict=True):
        ax.set_title(heading, fontsize=9)
    for panels, example, label in zip(axes, expert_cases, ("а", "б"), strict=True):
        rows = example["rows"]
        for ax, image in zip(panels[:2], (example["marked"], example["cropped"]), strict=True):
            ax.imshow(image)
            ax.axis("off")
        panels[0].text(.035, .95, f"{label})", transform=panels[0].transAxes, va="top",
                       fontsize=10, weight="bold", bbox={"facecolor": "white", "edgecolor": "none"})
        for current, following in zip(panels[:-1], panels[1:], strict=True):
            x = (current.get_position().x1 + following.get_position().x0) / 2
            y = (current.get_position().y0 + current.get_position().y1) / 2
            fig.text(x, y, "→", ha="center", va="center", fontsize=10)
        panels[2].axis("off")
        table = panels[2].table(
            cellText=[[r["label"], num(r["logit"]), "Есть" if r["positive"] else "Нет"] for r in rows],
            colLabels=["Признак", "Логит", "Экспертная\nметка"],
            colWidths=[.50, .20, .30], cellLoc="center", bbox=[0, 0, 1, 1],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (i, j), cell in table.get_celld().items():
            cell.set_linewidth(.55)
            cell.PAD = .055
            cell.set_edgecolor("#B7C7D1")
            cell.set_facecolor("#E5F1F0" if not i or rows[i - 1]["positive"] else "white")
            if j == 0:
                cell.set_text_props(ha="left")
            if not i or (j == 2 and rows[i - 1]["positive"]):
                cell.set_text_props(weight="bold")
    save(fig, "example-chexpert", expert_sources, [example["rows"] for example in expert_cases])

    fig = plt.figure(figsize=(WIDTH, 3.25))
    grid = fig.add_gridspec(2, 3, height_ratios=[3.2, 1], left=.065, right=.96,
                            top=.87, bottom=.19, wspace=.10, hspace=.13)
    for i, (image, heading) in enumerate(chestxdet_panels(cases)):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(image)
        if i == 1:
            heading = "Увеличенный фрагмент\nДва контура выпота"
        else:
            heading = heading.replace(" · ", "\n")
        ax.set_title(heading, fontsize=9, weight="bold")
        ax.axis("off")
    ax = fig.add_subplot(grid[1, :])
    ax.set(xlim=(0, .6), xticks=np.arange(0, .61, .1), ylim=(-.32, .36),
           yticks=[], xlabel="Логит для плеврального выпота")
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_position(("data", 0))
    ax.spines["bottom"].set_color("#728393")
    decimals(ax, "x", digits=1)
    for case, marker, color in zip(cases, ("o", "D"), ("#007C83", "#94602F"), strict=True):
        score = case["logit"]
        ax.plot(score, 0, marker, color=color, markersize=6)
        status = "С меткой" if case["positive"] else "Без метки"
        label_x = score - .015 if case["positive"] else .6
        ax.text(label_x, .17, f"{status} · {num(score)}", ha="right", va="center",
                fontsize=11, weight="bold")
    low, high = (num(case["logit"]) for case in cases)
    fig.text(.5, .045, f"{high} > {low}: снимок без метки выпота ранжирован выше",
             ha="center", va="center", fontsize=10, weight="bold")
    save(fig, "example-chestxdet", external_sources,
         [{k: value for k, value in case.items() if k not in {"image", "zoom"}} for case in cases])


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,
                         "axes.titlesize":10,"axes.labelsize":10,"xtick.labelsize":9,
                         "ytick.labelsize":9,"legend.fontsize":9,"lines.linewidth":1.5,
                         "lines.markersize":4.5,"axes.linewidth":.7,
                         "pdf.fonttype":42,"savefig.facecolor":"white"})
    # Record the sources for the diagram as well as the computed figures.
    load("runs/full/metrics.json");load("runs/robustness/protocol.json")
    study_design();label_coverage();main_budget();per_finding();step_curve();cohort_effects()
    grid("zero-grid","runs/zero-grid/metrics.json")
    grid("zero-grid-refinement","runs/zero-grid-refinement/metrics.json")
    label_policy();peer_budget();factor_effects();external()
    finetuning_design();finetuning_curves();finetuning_effects();example_figures()
    manifest={"source_sha256":SOURCES,"figures":FIGURES,"text_width_mm":170,
              "renderer_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "minimum_font_pt":9,"statistical_resampling":False}
    (OUT/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
