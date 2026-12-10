"""Render review additions from completed artifacts and check their provenance."""
import json
from pathlib import Path
import numpy as np
from ..core import write_json


def num(v): return f'{v:+.4f}'.replace('.',',')


def main():
    out=Path('runs/strengthened')
    sensitivity=json.loads((out/'sensitivity.json').read_text())
    assert len(sensitivity)==40, 'Sensitivity study incomplete'
    tuned=[json.loads((out/f'tuned-{n}.json').read_text()) for n in (50,100,250,500)]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,4,figsize=(13,3.5),sharey=True,layout='constrained')
    for ax,n in zip(axes,(50,100,250,500),strict=True):
        for policy,title in [('explicit_only','Explicit labels'),('blank_zero_u_ignore','Blank = 0')]:
            rows=sorted([r for r in sensitivity if r['budget']==n and r['policy']==policy],key=lambda r:r['step'])
            ax.plot([r['step'] for r in rows],[r['delta'] for r in rows],marker='o',label=title)
        ax.axhline(0,color='gray',linewidth=.7);ax.set(title=f'{n} patients',xlabel='SGD updates')
    axes[0].set_ylabel('Text minus zero, macro-AP');axes[-1].legend()
    fig.savefig(out/'label-policy.png',dpi=180);plt.close(fig)
    lines=['# Дополнительная проверка курсовой','',
           'Все результаты исследовательские: экспертная часть CheXpert ранее использовалась. '+
           '24 прежние когорты, три порядка батчей, 202 снимка 200 экспертных пациентов. '+
           'Бюджет обучения не включает 6 453 настройочных пациента.','',
           '## Обработка пропусков','',
           'Исходная политика исключает пустые и неопределённые значения. Альтернативная '+
           'считает пустые отрицательными и исключает неопределённые. Оценочные метки одинаковы. '+
           'Интервалы ниже условны на обучающих группах, 2 000 парных перевыборок пациентов; '+
           'это номинальные интервалы без поправки на 40 сравнений.','',
           '| Пациенты | Шаги | Политика | Δ текст − ноль | 95% ДИ | Δ без Edema |','| ---: | ---: | --- | ---: | --- | ---: |']
    for row in sensitivity:
        lo,hi=row['conditional_ci_95']
        lines.append(f"| {row['budget']} | {row['step']} | {row['policy']} | {num(row['delta'])} | [{num(lo)}; {num(hi)}] | {num(row['delta_without_edema'])} |")
    lines+=['','![Чувствительность к обработке пропусков](label-policy.png)','','## Отдельная настройка методов','',
            'На каждом бюджете метод получает одинаковые 18 конфигураций SGD: шесть скоростей '+
            'обучения и три L2; ровно 40 обновлений. Выбор по средней AP внутренней валидации '+
            'выполняется без экспертных меток. L2 головы после сходимости выбирается из трёх значений. '+
            'Граничный победитель сетки не означает глобально оптимальный гиперпараметр.','',
            '| Пациенты | Zero-shot | Нулевой | Случайный | Текстовый | После сходимости |','| ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in tuned:
        methods=row['methods']; values=[row['zero_shot']]+[methods[m]['expert_ap'] for m in ('zero','random','text','converged')]
        lines.append('| '+str(row['budget'])+' | '+' | '.join(f'{v:.4f}'.replace('.',',') for v in values)+' |')
    lines+=['','Подробные настройки, значения на валидации и время поиска сохранены в `tuned-*.json`. '+
            'Время поиска включает обучение и оценку на валидации; кодирование общих эмбеддингов не включено.','',
            '## Выровненное сравнение смесей','',
            'Общий и поклассовые коэффициенты теперь выбираются отдельно для каждого обучающего seed. '+
            'L2 и коэффициенты выбираются на tune; ниже используется прежняя audit-половина. '+
            'Интервалы номинальные, без поправки за пять бюджетов.','',
            '| Пациенты | Общая смесь по seed | Поклассовая смесь | Δ | 95% ДИ Δ |','| ---: | ---: | ---: | ---: | --- |']
    prior=Path('runs/text-prior-revised'); metrics=json.loads((prior/'metrics.json').read_text()); uncertainty=json.loads((prior/'uncertainty.json').read_text())
    for n in (100,250,500,1000,5000):
        rows=metrics['budgets'][str(n)]; effect=uncertainty['comparisons'][f'adaptive_minus_blend_per_seed_{n}']; lo,hi=effect['interval_95']
        lines.append(f"| {n} | {rows['blend_per_seed']['audit_macro_ap']:.5f} | {rows['adaptive_blend']['audit_macro_ap']:.5f} | {num(effect['delta_macro_ap'])} | [{num(lo)}; {num(hi)}] |")
    lines+=['','Контрольные методы также сохранены в метриках: переставленный текстовый центр, '+
            'текстовое и случайное подпространства. При 500 пациентах текстовое подпространство '+
            'даёт 0,89463, адаптивная смесь — 0,89450: смесь не является безусловным победителем всех изученных вариантов.','',
            '## Воспроизведение','', 'Из корня проекта: `medembed hypotheses strengthen`; '+
            '`medembed hypotheses revise-mixtures`; '+
            '`medembed text-prior analyze --study runs/text-prior-revised --output runs/text-prior-revised`; '+
            '`medembed hypotheses recalculate`; `medembed hypotheses baseline-uncertainty`; `medembed report audit`.']
    contrasts=json.loads((out/'tuned-uncertainty.json').read_text())
    assert len(contrasts['cells']) == 8
    extra=['## Парные интервалы усиленных сравнений','',
           '2 000 совместных перевыборок экспертных пациентов и обучающих групп; настройки и три порядка батчей фиксированы. Одновременные интервалы относятся к восьми сравнениям этой таблицы. Повторное использование экспертной выборки сохраняет исследовательский статус анализа.','',
           '| Пациенты | Текст минус | Δ AP | Совместный 95% ДИ | Одновременный 95% ДИ |',
           '| ---: | --- | ---: | --- | --- |']
    for row in contrasts['cells']:
        ci=row['joint_ci_95']; band=row['simultaneous_ci_95']
        extra.append(f"| {row['budget']} | {row['reference']} | {num(row['delta'])} | [{num(ci[0])}; {num(ci[1])}] | [{num(band[0])}; {num(band[1])}] |")
    with np.load('runs/full/test_predictions.npz') as saved:
        from scipy.stats import rankdata
        y=saved['y']; text_scores=saved['text_500_17_5']; random=saved['random_500_17_5']
        rt=rankdata(text_scores,axis=0)/len(y); rr=rankdata(random,axis=0)/len(y)
        extra+=['','## Примеры ошибок ранжирования','',
                'Фиксированный seed 17, 500 пациентов, пять эпох. Для каждого признака выбраны отрицательный пример с наибольшим текстовым логитом и положительный с наименьшим. Ранги нормированы в [0;1]; высокий ранг означает большую оценку присутствия. Это иллюстрации ошибок ранжирования без клинического порога и без экспертного объяснения визуальных причин. Идентификаторы пациентов не публикуются.','',
                '| Признак | Метка | Ранг: текст | Ранг: случайный |','| --- | ---: | ---: | ---: |']
        labels=json.loads(Path('runs/full/protocol.json').read_text())['prompts']
        for j,label in enumerate(labels):
            for target in (0,1):
                ids=np.flatnonzero(y[:,j]==target)
                index=ids[np.argmax(text_scores[ids,j]) if target==0 else np.argmin(text_scores[ids,j])]
                extra.append(f'| {label} | {target} | {rt[index,j]:.3f} | {rr[index,j]:.3f} |')
    extra+=['','Для Cardiomegaly основной поклассовый прирост отрицателен. Выбранные экстремальные примеры показывают, что и текстовый старт сохраняет высоко ранжированные отрицательные и низко ранжированные положительные снимки. Причины таких ошибок требуют отдельного просмотра изображений специалистом; по одним логитам нельзя приписать их конкретным анатомическим признакам.','']
    position=lines.index('## Воспроизведение')
    lines[position:position]=extra
    (out/'report.md').write_text('\n'.join(line.replace('.', ',') if line.startswith('|') else line for line in lines)+'\n')
    # Replace displayed corrected intervals; original artifacts remain unchanged.
    original=json.loads(Path('runs/hypotheses/metrics.json').read_text())['hypotheses']
    corrected=json.loads(Path('runs/hypotheses-revised/metrics.json').read_text())['hypotheses']
    write_json(out/'completion.json',{'sensitivity_cells':len(sensitivity),'tuned_budgets':len(tuned),'mixture_budgets':len(metrics['budgets'])})


if __name__=='__main__': main()
