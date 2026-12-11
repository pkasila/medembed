"""Produce LaTeX and tabular reports only from completed CPU fine-tuning results."""
import csv
import hashlib
import json
import numpy as np

from ..paths import project_root

ROOT=project_root()
OUT=ROOT/'runs/encoder-finetuning'
METHODS=['frozen_random','frozen_text','partial_random','partial_text']
NAMES={'frozen_random':'Фиксированный, случайный','frozen_text':'Фиксированный, текстовый',
       'partial_random':'Частичная настройка, случайный','partial_text':'Частичная настройка, текстовый'}
SHORT={'frozen_random':'Фикс., случ.','frozen_text':'Фикс., текст','partial_random':'Част., случ.','partial_text':'Част., текст'}
LABELS=['Ателектаз','Кардиомегалия','Консолидация','Отёк','Плевральный выпот']
CONTRASTS={'partial_text_minus_frozen_text':'Настройка, текстовый старт',
           'partial_random_minus_frozen_random':'Настройка, случайный старт',
           'partial_text_minus_partial_random':'Текстовый – случайный',
           'interaction':'Взаимодействие'}


def num(x,digits=4,signed=False):
    return format(x,f'{"+" if signed else ""}.{digits}f').replace('.',',').replace('-','−')


def ci(values):return '{[}'+num(values[0],signed=True)+'; '+num(values[1],signed=True)+'{]}'


def table(caption,label,headers,rows,widths,keep_space=None):
    n=len(headers)
    columns=[]
    for i,w in enumerate(widths):
        align='raggedright' if i==0 else 'raggedleft'
        columns.append('>{\\'+align+r'\arraybackslash}p{(\columnwidth - '+str((n+1)*.4)+r'pt - '+str(n*2)+r'\tabcolsep) * \real{'+str(w)+'}}')
    head = (
        ' & '.join(
            rf'\begin{{tableheadcell}}{header}\end{{tableheadcell}}'
            for header in headers
        )
        + r' \\'
        + '\n'
        + r'\hline'
    )
    lines=[r'\begin{longtable}{|'+'|'.join(columns)+'|}',r'\caption{'+caption+r'}\label{'+label+r'}\\',r'\hline',head,
           r'\endfirsthead',r'\continuedtableheading',r'\hline',head,r'\endhead',r'\hline',r'\endlastfoot']
    if keep_space:lines.insert(0,r'\Needspace{'+keep_space+'}')
    for i, row in enumerate(rows):
        rule = (
            r'\noalign{\nobreak\hrule height\arrayrulewidth\nobreak}'
            if i == len(rows) - 2
            else r'\hline'
        )
        lines.extend([' & '.join(map(str, row)) + r' \\', rule])
    lines.append(r'\end{longtable}')
    return '\n'.join(lines)+'\n\n'


def direction(row):
    low,high=row['simultaneous_ci_95']
    if low>0:return 'нижняя граница одновременного интервала положительна'
    if high<0:return 'верхняя граница одновременного интервала отрицательна'
    return 'одновременный интервал допускает оба направления разности'


def main():
    complete=json.loads((OUT/'completion.json').read_text())
    assert complete['candidates']==36 and complete['selected_models']==12
    for name,suffix in [('metrics','json'),('predictions','npz'),('uncertainty','json')]:
        assert hashlib.sha256((OUT/f'{name}.{suffix}').read_bytes()).hexdigest()==complete[f'{name}_sha256'], name
    metrics=json.loads((OUT/'metrics.json').read_text());uncertainty=json.loads((OUT/'uncertainty.json').read_text())
    cache=json.loads((OUT/'cache-completion.json').read_text())
    choices=metrics['selected'];methods=metrics['methods'];records=[json.loads(p.read_text()) for p in sorted((OUT/'candidates').glob('*/complete.json'))]
    assert len(records)==36
    lookup={(r['dataset'],r['contrast']):r for r in uncertainty['contrasts']}
    primary={d:lookup[d,'partial_text_minus_frozen_text'] for d in ['expert','external']}
    params={m:next(x['trainable_parameters'] for x in records if x['method']==m) for m in METHODS}
    total_seconds=sum(r['seconds'] for r in records);cache_seconds=sum(cache['timings_seconds'].values())
    peak=max(r['peak_rss_mib'] for r in records)
    rows=[]
    for m in METHODS:
        r=methods[m]
        rows.append([NAMES[m],num(r['expert']['macro_ap']),num(r['expert']['macro_auroc']),num(r['external']['macro_ap']),num(r['external']['macro_auroc'])])
    text=r'''Четыре варианта адаптации с AdamW сравниваются на одних и тех же разбиениях. Для подбора параметров используется общая сетка значений. На CheXpert оценивались пять признаков, на ChestX-Det~– четыре.

'''
    pairs={m:(choices[m]['rate'],choices[m]['epoch']) for m in METHODS}
    common=['frozen_random','frozen_text','partial_random']
    if len(set(pairs[m] for m in common))==1:
        rate,epoch=pairs[common[0]]
        text+='При фиксированном энкодере с обоими способами инициализации и при дообучении со случайной инициализацией выбраны скорость обучения классификатора '+num(rate,digits=4)+' и число эпох '+str(epoch)+'. При дообучении с текстовой инициализацией выбраны скорость '+num(choices['partial_text']['rate'],digits=4)+' и число эпох '+str(choices['partial_text']['epoch'])+'. '
    else:
        text+='Скорость обучения классификатора и число эпох подобраны отдельно для каждого варианта. Выбранные параметры приведены в виде пар (скорость, число эпох): '+ ', '.join(NAMES[m].lower()+' – ('+num(choices[m]['rate'],digits=4)+', '+str(choices[m]['epoch'])+')' for m in METHODS)+'. '
    text+='Скорость обучения последнего блока в 100 раз меньше скорости обучения классификатора.\n\n'
    text+=r'''\Needspace{9\baselineskip}
Средние значения метрик за три повтора обучения приведены в таблице~\ref{tab:finetuning-quality}.

'''
    text+=table('Macro-AP и macro-AUROC при фиксированном энкодере и частичной настройке','tab:finetuning-quality',
                ['Вариант адаптации','CheXpert AP','CheXpert AUROC','ChestX-Det AP','ChestX-Det AUROC'],rows,[.36,.16,.16,.16,.16])
    text+=r'''\begin{samepage}
Кривые macro-AP на внутренней валидационной выборке приведены на рисунке~\ref{fig:finetuning-curves}.
\par\nopagebreak
\begin{figure}[H]
\centering
\includegraphics[width=0.90\textwidth]{runs/coursework-figures/finetuning-curves.pdf}
\caption{Macro-AP на внутренней валидационной выборке при выбранной скорости обучения каждого варианта. Тонкие линии соответствуют трём повторам обучения, толстые~– средним значениям. Точка отмечает выбранную эпоху. Метки получены из рентгенологических заключений.}\label{fig:finetuning-curves}
\end{figure}
\end{samepage}
\FloatBarrier

'''
    rows=[]
    for dataset,display in [('expert','CheXpert'),('external','ChestX-Det')]:
        for contrast in CONTRASTS:
            r=lookup[dataset,contrast]
            rows.append([display+': '+CONTRASTS[contrast].lower(),num(r['estimate'],signed=True),ci(r['ordinary_ci_95']),ci(r['simultaneous_ci_95'])])
    text+='Сравнивались эффекты дообучения при каждом способе инициализации, разность между способами инициализации при дообучении и взаимодействие факторов. Одновременные интервалы охватывают восемь сравнений на двух наборах данных.\n\n'
    text+=r'\Needspace{8\baselineskip}'+'\n'
    text+='Оценки разностей и доверительные интервалы приведены в таблице~\\ref{tab:finetuning-contrasts}.\n\n'
    text+=table('Разности macro-AP в эксперименте частичной настройки','tab:finetuning-contrasts',
                ['Набор и контраст','Δ macro-AP','Обычный 95\\% ДИ','Одновременный 95\\% ДИ'],rows,[.4,.12,.24,.24])
    text+=r'''\begin{samepage}
Оценки и одновременные интервалы показаны на рисунке~\ref{fig:finetuning-effects}.
\par\nopagebreak
\begin{figure}[H]
\centering
\includegraphics[width=0.82\textwidth,trim=0 19bp 0 10bp,clip]{runs/coursework-figures/finetuning-effects.pdf}
\caption{Контрасты частичной настройки с одновременными 95\% ДИ для восьми сравнений. Единицы бутстрепа: пациенты CheXpert и снимки ChestX-Det. Разбиения и параметры фиксированы.}\label{fig:finetuning-effects}
\end{figure}
\end{samepage}
\FloatBarrier

'''
    text += (
        'При текстовом старте разность между дообучением и фиксированным энкодером '
        f"составила {num(primary['expert']['estimate'], signed=True)} macro-AP на CheXpert "
        f"и {num(primary['external']['estimate'], signed=True)} на ChestX-Det. "
        f"На CheXpert {direction(primary['expert'])}, "
        f"на ChestX-Det {direction(primary['external'])}.\n\n"
    )
    text+='Взаимодействие – разность эффектов дообучения при двух стартах. На CheXpert она равна '+num(lookup['expert','interaction']['estimate'],signed=True)+', на ChestX-Det~– '+num(lookup['external','interaction']['estimate'],signed=True)+'. В первом случае '+direction(lookup['expert','interaction'])+', во втором '+direction(lookup['external','interaction'])+'.\n\n'
    delta=[]
    for j,label in enumerate(LABELS):
        pt=np.mean([r['classes'][j]['ap'] for r in methods['partial_text']['expert']['per_seed']]);fr=np.mean([r['classes'][j]['ap'] for r in methods['frozen_text']['expert']['per_seed']])
        delta.append((float(pt-fr),label))
    high=max(delta);low=min(delta)
    if all(x>0 for x,_ in delta):text+='При текстовом старте дообучение повысило точечную AP всех пяти признаков CheXpert. '
    text+='Наибольшая разность – «'+high[1].lower()+'» ('+num(high[0],signed=True)+'), наименьшая – «'+low[1].lower()+'» ('+num(low[0],signed=True)+'). Поклассовые AP, AUROC и число меток обоих знаков приведены в приложении~\\ref{app:finetuning-details}.\n\n'
    text+='При фиксированном энкодере обучалось '+f"{params['frozen_text']:,}".replace(',','\\,')+' параметров классификатора, при частичной настройке~– '+f"{params['partial_text']:,}".replace(',','\\,')+' параметров. Во всех повторах менялись веса только последнего блока энкодера.\n\n'
    initialization_effects=[lookup[d,'partial_text_minus_partial_random'] for d in ['expert','external']]
    if all(r['simultaneous_ci_95'][0]>0 for r in initialization_effects):
        text+='При дообучении одновременные интервалы разности между текстовой и случайной инициализациями лежат выше нуля на обоих наборах.\n\n'
    external_auc=methods['partial_text']['external']['macro_auroc']
    frozen_auc=methods['frozen_text']['external']['macro_auroc']
    if external_auc<frozen_auc:
        text+='При текстовой инициализации на ChestX-Det дообучение снизило оценку macro-AUROC с '+num(frozen_auc)+' до '+num(external_auc)+'. Доверительные интервалы рассчитаны для macro-AP.\n\n'
    (OUT/'results.tex').write_text(text)
    expert_interaction = lookup['expert', 'interaction']
    external_interaction = lookup['external', 'interaction']
    summary = (
        r'Гипотеза 2. '
        'Разность эффектов дообучения при текстовой и случайной инициализациях '
        f"составила {num(expert_interaction['estimate'], signed=True)} macro-AP на CheXpert "
        f"(одновременный 95\\% ДИ {ci(expert_interaction['simultaneous_ci_95'])}). "
        f"На ChestX-Det разность составила {num(external_interaction['estimate'], signed=True)} "
        f"(ДИ {ci(external_interaction['simultaneous_ci_95'])}). "
        f"На CheXpert {direction(expert_interaction)}, "
        f"на ChestX-Det {direction(external_interaction)}.\n\n"
        'Скорость обучения и число эпох подобраны отдельно для каждого варианта. '
        'При текстовой инициализации разность между дообучением и фиксированным энкодером составила '
        f"{num(primary['expert']['estimate'], signed=True)} macro-AP на CheXpert "
        f"(одновременный 95\\% ДИ {ci(primary['expert']['simultaneous_ci_95'])}) "
        f"и {num(primary['external']['estimate'], signed=True)} на ChestX-Det "
        f"(ДИ {ci(primary['external']['simultaneous_ci_95'])}). "
        f"На ChestX-Det {direction(primary['external'])}.\n"
    )
    (OUT/'conclusion.tex').write_text(summary)
    runtime = (
        'При фиксированном энкодере обучаются '
        + f"{params['frozen_text']:,}".replace(',', '\\,')
        + ' параметров классификатора, при частичной настройке~– '
        + f"{params['partial_text']:,}".replace(',', '\\,')
        + '. Во всех запусках дообучения менялись веса последнего блока, параметры остальных блоков сохранялись. '
        f'Формирование сохранённых представлений заняло {num(cache_seconds / 60, 1)} мин, '
        'без загрузки модели и итогового расчёта контрольных сумм. '
        f'Все 36 запусков заняли {num(total_seconds / 60, 1)} мин вместе с валидацией и сохранением состояний. '
        f'Пиковый RSS процесса обучения с учётом отображённых в память файлов составил {num(peak, 1)} МиБ.\n\n'
    )
    (OUT/'runtime.tex').write_text(runtime)
    sgd = json.loads((ROOT / 'runs/full/metrics.json').read_text())['primary']
    abstract_values = {
        'AbstractSgdPatients': str(sgd['size']),
        'AbstractSgdDelta': num(sgd['delta_macro_ap'], signed=True),
        'AbstractSgdInterval': ci(sgd['interval_95']),
        'AbstractChexpertDelta': num(primary['expert']['estimate'], signed=True),
        'AbstractChexpertInterval': ci(primary['expert']['simultaneous_ci_95']),
        'AbstractExternalDelta': num(primary['external']['estimate'], signed=True),
        'AbstractExternalInterval': ci(primary['external']['simultaneous_ci_95']),
        'AbstractChexpertInteraction': num(expert_interaction['estimate'], signed=True),
        'AbstractExternalInteraction': num(external_interaction['estimate'], signed=True),
        'AbstractExternalInteractionInterval': ci(external_interaction['simultaneous_ci_95']),
    }
    definitions = []
    for command, value in abstract_values.items():
        localized = value.replace(',', r'\AbstractDecimal{}')
        definitions.append(r'\newcommand{\%s}{%s}' % (command, localized))
    (OUT/'abstract.tex').write_text('\n'.join(definitions) + '\n')
    # Detailed per-finding results are included in the appendix and CSV.
    details=(
        'В таблицах~\\ref{tab:finetuning-ap} и~\\ref{tab:finetuning-auroc} приведены AP и AUROC '
        'для каждого признака. Оценки усреднены по трём повторам обучения и имеют описательный характер.\n\n'
        '«Фикс.» означает фиксированный энкодер, «част.» – дообучение его последнего блока. '
        '«Случ.» и «текст» обозначают случайную и текстовую инициализации классификатора. '
        'В столбце «Метки + / −» приведены числа положительных и отрицательных меток.\n\n'
    )
    csv_rows=[]
    for key,caption in [('ap','AP'),('auroc','AUROC')]:
        detailed=[]
        for dataset,display in [('expert','CheXpert'),('external','ChestX-Det')]:
            labels=LABELS if dataset=='expert' else [LABELS[i] for i in [0,1,2,4]]
            for j,label in enumerate(labels):
                values=[np.mean([r['classes'][j][key] for r in methods[m][dataset]['per_seed']]) for m in METHODS]
                counts=methods['frozen_random'][dataset]['per_seed'][0]['classes'][j]
                prefix=[display+': '+label.lower()]+([str(counts['positive'])+' / '+str(counts['negative'])] if key=='ap' else [])
                detailed.append(prefix+[num(v) for v in values])
                csv_rows.extend([{'dataset':dataset,'label':label,'metric':key,'method':m,'value':float(v),'positive':counts['positive'],'negative':counts['negative']} for m,v in zip(METHODS,values)])
        details+=table('Поклассовая '+caption+' четырёх вариантов адаптации','tab:finetuning-'+key,
                       ['Набор и признак ('+caption+')']+(['Метки + / −'] if key=='ap' else [])+[SHORT[m] for m in METHODS],
                       detailed,[.32,.16,.13,.13,.13,.13] if key=='ap' else [.36,.16,.16,.16,.16])
    (OUT/'per-finding.tex').write_text(details)
    with (OUT/'per-finding.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(csv_rows[0]));w.writeheader();w.writerows(csv_rows)
    report=['# Частичная тонкая настройка BiomedCLIP','',summary.replace('\\%','%'),'',
            '## Выбранные параметры','',json.dumps(choices,ensure_ascii=False,indent=2),'',
            f'Кэш: {cache_seconds:.1f} с. Траектории с валидацией и сохранениями: {total_seconds:.1f} с. Пик RSS: {peak:.1f} МиБ.']
    (OUT/'report.md').write_text('\n'.join(report)+'\n')
    print('Fine-tuning report generated from 36 completed trajectories.')


if __name__=='__main__':main()
