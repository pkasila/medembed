"""Produce LaTeX and tabular reports only from completed CPU fine-tuning results."""
import csv
import re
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
CONTRASTS={'partial_text_minus_frozen_text':'Настройка при текстовом старте',
           'partial_random_minus_frozen_random':'Настройка при случайном старте',
           'partial_text_minus_partial_random':'Текстовый минус случайный старт',
           'interaction':'Взаимодействие факторов'}


def num(x,digits=4,signed=False):
    return format(x,f'{"+" if signed else ""}.{digits}f').replace('.',',').replace('-','−')


def ci(values):return '{[}'+num(values[0],signed=True)+'; '+num(values[1],signed=True)+'{]}'


def table(caption,label,headers,rows,widths,keep_space=None):
    n=len(headers)
    columns=[]
    for i,w in enumerate(widths):
        align='raggedright' if i==0 else 'raggedleft'
        columns.append('>{\\'+align+r'\arraybackslash}p{(\columnwidth - '+str((n+1)*.4)+r'pt - '+str(n*2)+r'\tabcolsep) * \real{'+str(w)+'}}')
    head=' & '.join(headers)+r' \\'+ '\n'+r'\hline'+'\n'
    lines=[r'\begin{longtable}{|'+'|'.join(columns)+'|}',r'\caption{'+caption+r'}\label{'+label+r'}\\',r'\hline',head,
           r'\endfirsthead',r'\continuedtableheading',r'\hline',head,r'\endhead',r'\hline',r'\endlastfoot']
    if keep_space:lines.insert(0,r'\Needspace{'+keep_space+'}')
    for row in rows:lines.extend([' & '.join(map(str,row))+r' \\',r'\hline'])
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
    text=r'''Четыре варианта адаптации BiomedCLIP сравниваются при одинаковых данных, оптимизаторе AdamW и сетке поиска. Результаты исходного SGD-прогона относятся к другому протоколу; разность с ними нельзя приписать только изменению энкодера. В таблице~\ref{tab:finetuning-quality} представлены средние метрики отдельных голов трёх seed: по пяти признакам CheXpert и четырём признакам ChestX-Det. Ансамбль логитов не используется.

'''
    text+=table('Macro-AP и macro-AUROC при фиксированном энкодере и частичной настройке','tab:finetuning-quality',
                ['Вариант адаптации','CheXpert AP','CheXpert AUROC','ChestX-Det AP','ChestX-Det AUROC'],rows,[.36,.16,.16,.16,.16],keep_space=r'12\baselineskip')
    pairs={m:(choices[m]['rate'],choices[m]['epoch']) for m in METHODS}
    common=['frozen_random','frozen_text','partial_random']
    if len(set(pairs[m] for m in common))==1:
        rate,epoch=pairs[common[0]]
        text+='Для обоих фиксированных вариантов и частичной настройки со случайным стартом выбраны скорость головы '+num(rate,digits=4)+' и эпоха '+str(epoch)+'. Для частичной настройки с текстовым стартом выбраны скорость '+num(choices['partial_text']['rate'],digits=4)+' и эпоха '+str(choices['partial_text']['epoch'])+'. '
    else:
        text+='Выбранные сочетания скорости головы и эпохи: '+ '; '.join(NAMES[m].lower()+' --- '+num(choices[m]['rate'],digits=4)+', эпоха '+str(choices[m]['epoch']) for m in METHODS)+'. '
    text+='Скорость обучаемого блока в 100 раз меньше. Это сравнение выбранных процедур; состав обучаемых параметров, скорость и число обновлений совместно определяют результат.\n\n'
    text+=r'''\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{runs/coursework-figures/finetuning-curves.pdf}
\caption{Валидационная macro-AP при выбранной для каждого варианта скорости обучения. Тонкие линии соответствуют трём seed, толстые --- их средним; выделенная точка обозначает выбранную эпоху. Валидационные метки извлечены из заключений, их абсолютная AP не сопоставляется с экспертной.}\label{fig:finetuning-curves}
\end{figure}
\FloatBarrier

'''
    rows=[]
    for dataset,display in [('expert','CheXpert'),('external','ChestX-Det')]:
        for contrast in CONTRASTS:
            r=lookup[dataset,contrast]
            rows.append([display+': '+CONTRASTS[contrast].lower(),num(r['estimate'],signed=True),ci(r['ordinary_ci_95']),ci(r['simultaneous_ci_95'])])
    text+='Таблица~\\ref{tab:finetuning-contrasts} содержит разности выбранных процедур: эффект режима при каждом старте, эффект текста внутри частичной настройки и их взаимодействие. Приближённое одновременное покрытие относится к восьми сравнениям двух наборов.\n\n'
    text+=table('Разности macro-AP в эксперименте частичной настройки','tab:finetuning-contrasts',
                ['Набор и контраст','Δ macro-AP','Обычный 95\\% ДИ','Одновременный 95\\% ДИ'],rows,[.4,.12,.24,.24])
    text += (
        'При текстовом старте разность частичной настройки и фиксированного энкодера '
        f"составила {num(primary['expert']['estimate'], signed=True)} macro-AP на CheXpert "
        f"и {num(primary['external']['estimate'], signed=True)} на ChestX-Det. "
        f"На CheXpert {direction(primary['expert'])}, "
        f"на ChestX-Det {direction(primary['external'])}.\n\n"
    )
    text+=r'''\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{runs/coursework-figures/finetuning-effects.pdf}
\caption{Контрасты частичной настройки на CheXpert и ChestX-Det. Отрезки --- одновременные 95\% ДИ для общего семейства восьми сравнений. Обучающие seed и выбранные настройки фиксированы; на CheXpert перевыбираются пациенты, на ChestX-Det --- снимки.}\label{fig:finetuning-effects}
\end{figure}
\FloatBarrier

'''
    text+='Знак взаимодействия показывает, насколько эффект частичной настройки при текстовом старте отличается от эффекта при случайном. На CheXpert эта разность равна '+num(lookup['expert','interaction']['estimate'],signed=True)+', на ChestX-Det '+num(lookup['external','interaction']['estimate'],signed=True)+'. В первом случае '+direction(lookup['expert','interaction'])+', во втором '+direction(lookup['external','interaction'])+'.\n\n'
    delta=[]
    for j,label in enumerate(LABELS):
        pt=np.mean([r['classes'][j]['ap'] for r in methods['partial_text']['expert']['per_seed']]);fr=np.mean([r['classes'][j]['ap'] for r in methods['frozen_text']['expert']['per_seed']])
        delta.append((float(pt-fr),label))
    high=max(delta);low=min(delta)
    if all(x>0 for x,_ in delta):text+='При текстовом старте частичная настройка даёт положительные точечные разности AP относительно фиксированного энкодера для всех пяти признаков CheXpert. '
    text+='Наибольшая разность относится к признаку «'+high[1].lower()+'» ('+num(high[0],signed=True)+'), наименьшая --- к признаку «'+low[1].lower()+'» ('+num(low[0],signed=True)+'). Эти оценки описательны; отдельные проверки значимости не выполнялись. Полные AP, AUROC и размеры классов приведены в электронном приложении~\\ref{supp-app:finetuning-details}.\n\n'
    text+='При фиксированном энкодере обучаются '+f"{params['frozen_text']:,}".replace(',','\\,')+' параметров головы; при частичной настройке --- '+f"{params['partial_text']:,}".replace(',','\\,')+' параметров. Изменение весов последнего блока и неизменность остальных частей проверены для всех траекторий.\n\n'
    initialization_effects=[lookup[d,'partial_text_minus_partial_random'] for d in ['expert','external']]
    if all(r['simultaneous_ci_95'][0]>0 for r in initialization_effects):
        text+='При частичной настройке преимущество текстового старта над случайным имеет положительные нижние границы одновременных интервалов на обоих наборах. Поддержка этого сравнения сохраняется после отдельного подбора параметров вариантов. Само дообучение относительно фиксированного энкодера оценивается другим контрастом и на внешних данных остаётся неопределённым.\n\n'
    external_auc=methods['partial_text']['external']['macro_auroc']
    frozen_auc=methods['frozen_text']['external']['macro_auroc']
    if external_auc<frozen_auc:
        text+='На ChestX-Det точечная macro-AUROC при частичной настройке ниже: '+num(external_auc)+' против '+num(frozen_auc)+' у фиксированного энкодера. Поэтому положительная точечная разность AP не означает согласованного улучшения обеих метрик. Интервальное сравнение в этой серии выполнено только для macro-AP.\n\n'
    text=re.sub(r'\\ref\{supp-[^}]+\}',lambda m:'{'+m[0]+'}',text)
    (OUT/'results.tex').write_text(text)
    expert_interaction = lookup['expert', 'interaction']
    external_interaction = lookup['external', 'interaction']
    summary = (
        r'\textbf{Гипотеза 2.} '
        'Разность эффектов частичной настройки при текстовом и случайном стартах '
        f"составила {num(expert_interaction['estimate'], signed=True)} macro-AP на CheXpert "
        f"(одновременный 95\\% ДИ {ci(expert_interaction['simultaneous_ci_95'])}). "
        f"На ChestX-Det разность составила {num(external_interaction['estimate'], signed=True)} "
        f"(ДИ {ci(external_interaction['simultaneous_ci_95'])}). "
        f"На CheXpert {direction(expert_interaction)}, "
        f"на ChestX-Det {direction(external_interaction)}.\n\n"
        'При текстовом старте отдельно настроенная процедура с дообучением дала '
        f"{num(primary['expert']['estimate'], signed=True)} macro-AP на CheXpert "
        f"(одновременный 95\\% ДИ {ci(primary['expert']['simultaneous_ci_95'])}) "
        f"и {num(primary['external']['estimate'], signed=True)} на ChestX-Det "
        f"(ДИ {ci(primary['external']['simultaneous_ci_95'])}) относительно фиксированного "
        f"энкодера. На ChestX-Det {direction(primary['external'])}.\n"
    )
    (OUT/'conclusion.tex').write_text(summary)
    runtime='При фиксированном энкодере обучаются '+f"{params['frozen_text']:,}".replace(',','\\,')+' параметров головы; при частичной настройке '+f"{params['partial_text']:,}".replace(',','\\,')+' параметров. Изменение весов последнего блока и неизменность остальных частей проверены для всех траекторий. Кодирование разбиений по внутренним таймерам кэша заняло '+num(cache_seconds/60,1)+' мин без учёта загрузки модели и заключительного хеширования файлов; суммарное время 36 траекторий, включая валидацию и сохранение состояний, '+num(total_seconds/60,1)+' мин. Пик RSS процесса обучения составил '+num(peak,1)+' МиБ и включает отображённые в память файлы кэша; это максимум процесса, а не отдельная оценка для каждого метода.\n\n'
    (OUT/'runtime.tex').write_text(runtime)
    abstract=r'''Цель работы --- оценить, как текстовая инициализация классификатора и частичное дообучение BiomedCLIP меняют качество ранжирования фронтальных рентгенограмм при неполной многометочной разметке. Использованы пациентские разбиения CheXpert и маскирование неизвестных меток. Настройки выбирались на внутренней валидации, а неопределённость оценивалась парным бутстрепом.

В первой серии при фиксированном энкодере, 500 обучающих пациентах и пяти эпохах SGD прирост macro-AP текстового старта относительно случайного составил +0,0325 (парный 95\% ДИ {[}+0,0039; +0,0676{]}). Устойчивость проверена на новых обучающих группах с прежней экспертной выборкой. Во второй серии с AdamW сопоставлены четыре сочетания режима энкодера и инициализации классификатора.

'''
    abstract += (
        'При текстовом старте разность между частичной настройкой и фиксированным '
        f"энкодером составила {num(primary['expert']['estimate'], signed=True)} macro-AP "
        f"на CheXpert и {num(primary['external']['estimate'], signed=True)} на ChestX-Det. "
        'Одновременные 95\\% ДИ для восьми контрастов составили '
        f"{ci(primary['expert']['simultaneous_ci_95'])} и "
        f"{ci(primary['external']['simultaneous_ci_95'])} соответственно. "
        f"На ChestX-Det {direction(primary['external'])}. "
        'Сравнения имеют исследовательский характер, поскольку оценочные выборки '
        'использовались повторно.\n\n'
    )
    (OUT/'abstract.tex').write_text(abstract)
    # Detailed per-finding results remain accessible in the electronic supplement and CSV.
    details='В таблицах~\\ref{tab:finetuning-ap} и~\\ref{tab:finetuning-auroc} приведены поклассовые AP и AUROC, усреднённые по трём головам. Оценки описательные.\n\n'
    details+='«Фикс.» означает фиксированный энкодер, «част.» --- обучение последнего блока, «случ.» и «текст» --- инициализации головы. В столбце «Метки + / −» указаны числа положительных и отрицательных меток.\n\n'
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
