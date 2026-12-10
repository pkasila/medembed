"""Render and audit the matched-budget peer comparison; update coursework."""
import json
from pathlib import Path
import re
import numpy as np
from ..experiments.compare_peers import OUT,BUDGETS
from ..core import write_json,digest,average,scores

NAMES={'text_sgd':'Текстовый SGD','lp_text':'LP+text-Bin (выбор шага)',
       'lp_text_40':'LP+text-Bin (40 шагов)','ss_text':'SS-Text-Bin',
       'ss_text_plus':'SS-Text+-Bin, код','ss_text_plus_paper':'SS-Text+-Bin, формулы'}


def number(x,signed=False):return format(x,'+.4f' if signed else '.4f').replace('.',',').replace('-','−')


def main():
    base=json.loads((OUT/'metrics.json').read_text());extension=json.loads((OUT/'extensions.json').read_text())
    uncertainty=json.loads((OUT/'uncertainty.json').read_text())
    assert len(base['studies'])==8 and len(extension['studies'])==8 and len(uncertainty['cells'])==44
    studies={(s['regime'],s['budget']):s for s in base['studies']}
    extended={(s['regime'],s['budget']):s for s in extension['studies']}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,layout='constrained')
    for ax,regime,title,color in zip(axes,('shared_validation','total_budget'),
            ('Общая валидация: 6 453 пациента','Строгий бюджет: всего N пациентов'),('#23628d','#a35120'),strict=True):
        cells=[next(c for c in uncertainty['cells'] if c['regime']==regime and c['budget']==n and c['reference']=='lp_text') for n in BUDGETS]
        point=np.array([c['delta'] for c in cells]);ci=np.array([c['simultaneous_ci_95'] for c in cells])
        ax.axhline(0,color='gray',linewidth=.8)
        ax.errorbar(BUDGETS,point,yerr=np.stack((point-ci[:,0],ci[:,1]-point)),fmt='o-',color=color,capsize=4)
        ax.set(title=title,xticks=BUDGETS,xlabel='Пациенты N');ax.grid(axis='y',alpha=.25)
    axes[0].set_ylabel('Δ macro-AP: текстовый SGD − LP+text-Bin')
    fig.savefig(OUT/'budget-effects.png',dpi=180);plt.close(fig)
    lines=['# LP+text и SS-Text: прямое сравнение на CheXpert','',
           'Все результаты исследовательские: вновь используется прежняя экспертная выборка из 202 фронтальных снимков 200 пациентов. Энкодер BiomedCLIP заморожен. Сохраняются исходные 24 группы по 500 пациентов, вложенные бюджеты 50/100/250/500 и три повтора на тех же пациентах. Число повторов не увеличивает бюджет разметки.','',
           '## Адаптация опубликованных методов','',
           'Исходные алгоритмы решают многоклассовую задачу с взаимоисключающими метками. Здесь для каждого из пяти признаков обучается отдельная двухклассовая задача «отсутствует / присутствует». Неизвестные и неопределённые значения маскируются отдельно по признакам; один пациент может участвовать в нескольких бинарных задачах без повторного учёта разметки. Все методы используют одинаковые эмбеддинги и пары промптов. Это бинарные адаптации опубликованных подходов, а не репликация исходных многоклассовых бенчмарков.','',
           'LP+text-Bin сохраняет полнобатчевую оптимизацию, суммы визуальных прототипов, два текстовых множителя на признак, вычисляемые из данных скорости, momentum 0,9 и накопление градиента alpha из выпущенного кода. Максимум — 200 обновлений на бинарную задачу; выбирается один из шагов 40/80/120/160/200. Случайное смещение воспроизводимо задаётся теми же seed повторов. Число исходов фиксировано равным двум, даже если один отсутствует; его вклад в начальную оценку alpha равен нулю. При отсутствии всех известных меток сохраняется текстовая голова.','',
           'SS-Text-Bin и SS-Text+-Bin не используют валидацию. В варианте «код» сохранены коэффициенты 1/N или 1/K и отталкивание 2w−mean(w) официальной реализации. В варианте «формулы» SS-Text+ реализует уравнения (5)–(8): lambda=1/(K*tau), отталкивание от среднего остальных классов. Затем, как в выпущенном классификаторе, прототипы нормируются. Оба варианта приведены, поскольку код и формулы отличаются. Эта проверка добавлена после первых точечных оценок и также исследовательская.','',
           'Использована температура предобученного BiomedCLIP: exp(logit_scale)=85,2323. Сохраняется нормировка прототипов SS-Text. AP и AUROC вычисляются по разности положительного и отрицательного логитов: математически это тот же порядок, что у положительной вероятности двухклассового softmax, без численного насыщения вероятностей. Время и число обновлений методов различаются; равенство вычислительного бюджета не утверждается.','',
           '## Учёт разметки','',
           'Единица бюджета — уникальная запись пациента с исходными частичными метками. Измерения времени ручной разметки не проводились. Известные и исключённые метки одинаковы у соперников на общем support. Для каждого бюджета используются следующие числа пациентов:','',
           '| N | Общий support | Общая валидация | Строгий support итерационных методов | Их строгая настройка | Support SS при полной трате N |',
           '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for n in BUDGETS:lines.append(f'| {n} | {n} | 6453 | {n*4//5} | {n//5} | {n} |')
    lines+=['',
           'В режиме общей валидации всем доступен одинаковый пул: 24N обучающих пациентов и 6 453 общих настройочных пациента; общий выбор конфигурации использует повторные обучающие группы. Номинальный состав одного fit равен N+6453, но это не вся стоимость исследовательского выбора общей конфигурации. SS использует только support, и его меньшая потребность в разметке не скрывается. Текстовый SGD получает прежние отдельно подобранные параметры; LP+text выбирает общий checkpoint по средней macro-AP на той же валидации.','',
           'В строгом режиме каждой группе доступны только её первые N пациентов. Итерационные методы расходуют первые floor(0,8N) на обучение, оставшихся — на настройку. Никакие метки из других групп или большой общей валидации при выборе параметров не используются. Подбор выполняется независимо внутри каждой группы по средней masked BCE трёх повторов. Этот критерий определён и при отсутствии одного исхода в малой валидации, тогда как AP могла бы быть неопределённой. Текстовый SGD выбирает одну из прежних 18 конфигураций; LP+text — один из пяти шагов.','',
           'Основное сравнение при строгом бюджете позволяет SS использовать все N пациентов, поскольку валидация ему не требуется. Все методы тем самым расходуют N записей, но по-разному распределяют их между обучением и настройкой. Дополнительно сохранён контроль SS на тех же 80% support, что у итерационных методов. В строгом режиме суммарно приобретается 24N уникальных записей; повторения и бинарные задачи их не умножают. При полностью пустой настройочной маске предписан выбор первого кандидата без обращения к экспертной выборке.','',
           '## Результаты','']
    section=[]
    for regime,title in [('shared_validation','Общая настройочная выборка'),('total_budget','Ограничение на полное число пациентов N')]:
        table=[f'### {title}','',
               '| N | Текстовый SGD | LP+text, выбранный шаг | LP+text, 40 шагов | SS-Text | SS-Text+, код | SS-Text+, формулы | Zero-shot |',
               '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for n in BUDGETS:
            s=studies[regime,n];e=extended[regime,n]['results']
            ss_suffix='_all_budget' if regime=='total_budget' else ''
            get=lambda method:(s['results'][method] if not method.startswith('ss_text') else
                               (e[method+ss_suffix] if method+ss_suffix in e else s['results'][method]))['macro_ap']
            values=[get(m) for m in ('text_sgd','lp_text','lp_text_40','ss_text','ss_text_plus','ss_text_plus_paper')]+[s['zero_shot']['macro_ap']]
            table.append('| '+str(n)+' | '+' | '.join(number(v) for v in values)+' |')
        table+=['']
        lines+=table;section+=table
    lines+=['Выбор шага по BCE и выбор шага по AP отвечают разным критериям. Поэтому приведён также фиксированный 40-й шаг LP+text. Изменение результатов между режимами нельзя причинно приписать только размеру валидации: одновременно меняются support и критерий настройки.','',
            '## Неопределённость','',
            'Выполнены 2 000 парных перевыборок пациентов оценки и обучающих групп с общими весами для всех методов, бюджетов и режимов. Три повтора фиксированы и усредняются внутри группы; детерминированные прогнозы SS не считаются независимыми повторениями. Интервалы условны на выбранных настройках. Дополнительно построен один одновременный 95% интервал для семейства всех 44 контрастов, включая контроль SS на 80% support.','',
            '| Режим | N | Текстовый SGD минус | Δ macro-AP | Парный 95% ДИ | Одновременный 95% ДИ |','| --- | ---: | --- | ---: | --- | --- |']
    for c in uncertainty['cells']:
        ci,band=c['joint_ci_95'],c['simultaneous_ci_95']
        lines.append(f"| {c['regime']} | {c['budget']} | {c['reference']} | {number(c['delta'],True)} | [{number(ci[0],True)}; {number(ci[1],True)}] | [{number(band[0],True)}; {number(band[1],True)}] |")
    # Main-paper intervals use equal acquired-patient cost in each regime.
    compact=['### Интервалы прямого сравнения','',
             'В таблице Δ — текстовый SGD минус соперник; приведены одновременные 95% интервалы для всех 44 сравнений. Для строгого режима SS использует все N пациентов.','',
             '| Режим | N | Δ к LP+text [ДИ] | Δ к SS-Text [ДИ] | Δ к SS-Text+, код [ДИ] | Δ к SS-Text+, формулы [ДИ] |',
             '| --- | ---: | --- | --- | --- | --- |']
    for regime in ('shared_validation','total_budget'):
        for n in BUDGETS:
            refs=['lp_text']+[m+('_all_budget' if regime=='total_budget' else '') for m in ('ss_text','ss_text_plus','ss_text_plus_paper')]
            cells=[next(c for c in uncertainty['cells'] if (c['regime'],c['budget'],c['reference'])==(regime,n,m)) for m in refs]
            compact.append('| '+('Общая валидация' if regime=='shared_validation' else 'Всего N')+' | '+str(n)+' | '+' | '.join(f"{number(c['delta'],True)} [{number(c['simultaneous_ci_95'][0],True)}; {number(c['simultaneous_ci_95'][1],True)}]" for c in cells)+' |')
    lines+=['','![Разность текстового SGD и LP+text при двух бюджетах](budget-effects.png)','','На графике приведены одновременные 95% интервалы для семейства 44 контрастов.','','## Исходный код и воспроизведение','',
            'LP+text: https://github.com/FereshteShakeri/few-shot-MedVLMs/tree/9bc2af516bd25b8a5b87d7dfc4f67b90fdfe600f . SS-Text: https://github.com/jusiro/SS-Text/tree/4bc0c9e3b7b9e0f090079bcc51d7aa852806e91f . Неизменённые снимки исходников и SHA-256 находятся в `upstream/`. Тесты сверяют бинарные переносы с исполняемым исходным кодом; отдельный тест проверяет формулу SS-Text+ и нулевой градиент первого слагаемого до отталкивания.','',
            '`medembed peers fetch`; `medembed peers compare`; `medembed peers extend`; `medembed peers uncertainty`; `medembed peers report`; `python -m unittest discover -s tests -v`; `medembed report audit`.','',
            'Код в `pilot-pooled/` относится к предварительной проверке с общим выбором параметров по группам; эти оценки не являются результатами строгого N-бюджета и в таблицы не включены.']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    write_json(OUT/'completion.json',{'studies':8,'extension_studies':8,'contrasts':44})


if __name__=='__main__':main()
