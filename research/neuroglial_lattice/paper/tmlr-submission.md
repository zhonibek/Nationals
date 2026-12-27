# Подача статьи 1 в TMLR: что готово и что нужно от автора

*Составлено 2026-12-14 по страницам TMLR: [Author guide](https://jmlr.org/tmlr/author-guide.html),
[Editorial policies](https://jmlr.org/tmlr/editorial-policies.html),
[Editorial board](https://jmlr.org/tmlr/editorial-board.html). Перед подачей ещё раз сверьтесь с ними:
правила меняются.*

> **24 декабря: статьи 1 и 2 объединяются в одну, план в [merge-plan.md](merge-plan.md).** Название, ключевые утверждения и
> сроки ниже относятся к отдельной версии статьи 1 (коммит `ffda359`). Правила журнала и сведения об авторе остаются в силе.

## Сроки

- **Сделано 23 декабря:** проверка на 30 сидах закончена, вердикт `confirmed` (один такт: LayerNorm 0.891, астроцит 0.536).
- **Сделано 23 декабря:** проверка чтения ответа, вердикт `gap-not-shown`; статья переписана под него: новые название,
  аннотация, введение, заключение.
- **Подача: с 4 января 2027.** Исправление от 24 декабря: прежний план «подать 30–31 декабря» невыполним. TMLR закрыл
  приём 1 декабря на ежегодный перерыв и откроет его 4 января 2027
  ([главная страница TMLR](https://jmlr.org/tmlr/)). Значит, действуют правила 2027 года, см. следующий раздел.
- **Сделано 24 декабря:** опыт «ритм», вердикт `not-confirmed` (0.885 против 0.898), и новая проверка чтения на 84 старых
  моделях (`holds`, `no-gain`, `recovers`). Оба вошли в раздел 6, название статьи не меняется.
- **Сделано 24 декабря:** добавлены две близкие работы: Inui et al. (октябрь 2026, усреднение ответа по шагам) и Agrawal
  (Беркли, 3 декабря 2026, скачки точности от прохода к проходу). Усреднение мы больше не называем своим: нашим остаётся
  вопрос, меняет ли чтение исход сравнения архитектур. Ключевые утверждения ниже от этого не меняются.
- **До 4 января:** автор читает статью целиком и готовится к вопросам о ней.

## Правила TMLR с января 2027

Источники: блог TMLR, [1 декабря](https://blog.tmlr.org/2026/towards-more-ambitious-and-responsible-research/) и
[15 декабря](https://blog.tmlr.org/2026/a-few-more-policy-updates-for-2027/).

- **Взнос 20 долларов за подачу**, идёт OpenReview. Не возвращается, даже если статью отклонят без рецензии. Решает и
  платит автор.
- **Имена раскрываются в любом случае**, и при отказе, и при отзыве статьи (для подач с 2027 года).
- **Без рецензии отклоняют больше половины подач.** Планка выше: статья должна быть заметно серьёзнее учебного проекта.
  Журнал поощряет дополнения, например интерактивную визуализацию.
- **Возможно интервью с автором.** Часть авторов попросят ответить под видеозапись на вопросы о своей статье: что
  сделано, почему выбраны такие методы, что означают результаты. Готовиться по `en-guide.md` и `ru-guide.md`.
- **Поле «ключевые утверждения».** Список главных утверждений, он публичен и должен совпадать со статьёй. Готов ниже.
- **Поле «место в научных планах автора».** Одно-два предложения от первого лица. Публикуется, когда раскрывают имена.
- **Квота** теперь скользящая, 365 дней. Одна подача в неё укладывается.

## Что уже готово

- PDF по официальному шаблону TMLR, анонимный (`tmlr/main.pdf`). TMLR требует именно его стилевой файл.
  Ограничения по страницам на сайте нет, но слишком длинная статья задерживает рецензирование. У нас 22 страницы: 12
  основного текста, остальное — литература и приложения.
- Дополнительные материалы: ZIP, анонимизированный, с проверкой по списку запрещённых строк
  (`sh paper/build_supplement.sh`). Лимит TMLR — 100 МБ, только PDF или ZIP. Архив объединённой статьи собран 27 декабря: 68 МБ,
  все проверки и веса 336 сетей.
- Интерактивная страница `explorer/explorer.html`: двигаете такт и видите ответ каждой из 150 моделей проверки чтения.
  Работает без интернета, имён не содержит, входит в дополнение. Удобна и для подготовки к вопросам о статье.
- Ссылок на GitHub-репозиторий в статье нет и быть не должно: в адресе есть ваше имя, а рецензирование двойное
  слепое.

## Что нужно от вас

### 1. Профиль OpenReview

У каждого автора должен быть полный и активный профиль: аффилиация, конфликты интересов, публикации. Автора
нельзя добавить или убрать после подачи.

- **Имя:** Zhanibek Kassimov, как в статье.
- **Аффилиация.** Место и должность сейчас. Если вы студент, укажите университет и статус. Без аффилиации тоже
  можно, но её лучше указать.
- **E-mail.** По опыту, профиль с неинституциональной почтой (gmail) OpenReview проверяет вручную, и это может
  занять до двух недель. Страницы TMLR об этом молчат, проверьте на openreview.net. Если есть университетская
  почта, используйте её. Если профиля нет, его нужно создать **сейчас**, чтобы проверка успела пройти до января.
- **Конфликты интересов.** Домены организаций за последние 3 года, научный руководитель, соавторы за 3 года.
  Указывать ложные конфликты запрещено.

### 1а. Университет — указывать везде, где можно

Университет нужно указывать в каждой публикации, где это разрешено, чтобы его продвигать:

- **Профиль OpenReview:** Institution, Department, Domain.
- **Форма подачи TMLR:** аффилиация автора. Рецензенты её не видят, а редакторы видят.
- **Препринт на arXiv**, если выкладываем: собирается командой `python paper/make_preprint.py` в
  `paper/build/preprint/` (`preprint.pdf` и `arxiv-source.zip`), с вашим именем и полным названием университета.
- **Финальная версия после принятия:** то же, режим `[accepted]`.
- **Посты и объявления о статье:** название университета.

Нельзя только в одном месте: в анонимном PDF для рецензентов. Там правила двойного слепого рецензирования
запрещают любые следы автора и организации, поэтому `\author` скрыт шаблоном. Это не забывание, а требование
журнала.

**Название** (как в OpenReview): Innotech — University of Innovation & Technology, Powered by ASU®.

**Факультет и место:** Faculty of Cybersecurity, Almaty, Kazakhstan. Всё это уже вписано в блок `\author` в
`tmlr/main.tex`; в анонимном PDF оно не видно (проверено 23 декабря).

**Почта Innotech** в OpenReview подтверждена (со слов автора, 23 декабря). Осталось убедиться, что профиль активен.

### 2. Сведения для формы подачи

Рецензенты их не видят до решения.

- **Финансирование.** Не было (ответ автора, 23 декабря). Текст для формы:

  > None. Computing used the free T4 runtimes of Google Colab and Kaggle, and free cloud credits from Lightning AI and AMD Developer Cloud.

- **Конфликты интересов**, не видные из профиля.
- **Исследования с людьми.** Не было, поэтому IRB не нужен.
- **Broader impact statement.** Обязателен только при значимом риске вреда. У нас его нет, раздел не нужен.

### 3. Action editor

Авторы рекомендуют редактора, который поведёт статью. Сколько нужно назвать, на страницах не сказано; разумно
3–5. Кандидаты из списка TMLR, у которых в ключевых словах есть близкие к статье темы:

| Редактор | Организация | Почему подходит |
|---|---|---|
| Daniel Durstewitz | Heidelberg University | RNN, нелинейная динамика, вычислительная нейронаука |
| Razvan Pascanu | Mila | RNN, оптимизация, deep learning |
| Christopher Morris | RWTH Aachen | neural algorithmic reasoning, обобщение |
| Petar Veličković | University of Cambridge | algorithmic reasoning |
| Joao Sacramento | Google | вычислительная нейронаука, биологически правдоподобное обучение |
| Alexander S. Ecker | Göttingen | ML, вдохновлённое нейронаукой |
| Junpei Komiyama | MBZUAI | воспроизводимость, проверка гипотез |

Ни у кого в ключевых словах нет «normalization» или «length generalization». Я бы предложил Durstewitz,
Pascanu, Morris и Sacramento. Выбор и проверка конфликтов — ваши.

### 4. Авторство и ИИ

- **Ответственность.** По правилам TMLR LLM можно использовать как вспомогательный инструмент, но автор полностью
  отвечает за всё содержание, а LLM автором быть не может. Перед подачей прочитайте статью целиком и убедитесь,
  что каждое утверждение вам понятно и вы готовы его защищать. Для этого есть руководства `en-guide.md` и
  `ru-guide.md`.
- **Раскрытие помощи ИИ.** Упоминать ли её в благодарностях, решаете вы. Правила этого не требуют, но и не
  запрещают.

### 5. Двойная подача и препринт

- Статью нельзя одновременно подавать в другой рецензируемый архивный журнал или на конференцию. Воркшопы без
  трудов и arXiv разрешены.
- Препринт на arXiv можно выложить в любое время, анонимно или с именем. Но в версии для TMLR не должно быть
  ссылки на версию с именем.
- Вердикт опыта «ритм» получен 24 декабря, ждать больше нечего. Первая подача в cs.LG требует
  поручительства (endorsement) от автора, который там уже публиковался: запросить его нужно заранее. Решаете вы.

### 6. Квота

У TMLR есть ограничение на число подач на автора, с 2027 года скользящее, за 365 дней. Одна подача в него укладывается.

## День вердикта: порядок действий (выполнено 23 декабря, кроме чтения статьи автором)

Порядок был такой (срок был «последний прогон или 31 декабря, 23:59»), из папки `research/neuroglial_lattice`:

1. `python -m nglattice.confirm decide runs/confirm/fits --stage-b runs/tuning-stage-b` — вердикт. До этого
   момента результаты никто не открывает.
2. `python paper/build.py … --confirm runs/confirm/fits` — таблица, рисунок и числа.
3. `python paper/apply_verdict.py runs/confirm/fits/confirmation.json` — вставляет в статью заранее написанный
   текст этого вердикта. При `reversed` скрипт отказывается: статью переписываем вручную.
4. Сверить по записям прогонов версии программ, число прогонов на Lightning и число потерь.
5. Текст вердикта для короткого журнала в `paper/build/verdict.md`, затем `make_supplement.py … --verdict`.
6. Собрать PDF, проверить анонимность, прочитать статью целиком.

## Поля формы: готовы, можно копировать

*Название, TL;DR и аннотация ниже написаны для отдельной статьи 1. Для объединённой их надо взять из `tmlr/merged.tex`.*

- **Название:** When the Answer Oscillates: A Single Read-out Tick Overstates the Gap between Astrocyte-like Gain Control
  and LayerNorm in a Recurrent Lattice
- **Ключевые слова:** recurrent neural networks; evaluation; limit cycles; normalization; LayerNorm; astrocytes; glia;
  neuro-inspired machine learning; extrapolation; algorithmic reasoning; negative results; reproducibility
- **TL;DR:** Scored at a fixed step, astrocyte-like gain control in a recurrent lattice is clearly worse than LayerNorm; its
  answer oscillates, and once the output is averaged over a cycle the gap is no longer shown.
- **Дополнительные материалы:** `build/supplement.zip`, 68 МБ, анонимность проверена.
- **Аннотация** (числа совпадают с PDF):

> Recurrent networks that solve harder problems by iterating longer are usually scored at one fixed step. In a small 3D recurrent lattice trained on maze paths, we find that reading one step can decide a comparison between two ways of keeping activity bounded: per-cell LayerNorm, and slow, territorial gain control modelled on astrocytes. Read at fixed ticks, the astrocyte did not extrapolate better than LayerNorm in any predeclared comparison: not on two maze sizes, not on held-out mazes (LayerNorm ahead by +0.225, 2.75 pooled standard errors; 1.88 when the same seeds were retrained on another GPU platform), and not after tuning, in a confirmation with 30 fresh seeds per arm (+0.354, 5.83 pooled standard errors; 21 against 3 seeds extrapolate). But the astrocyte's activity oscillates, and so does its answer. A further check, predeclared after an exploratory look, read the confirmation's 60 models on fresh mazes with the output probability averaged over 14 ticks, about one cycle. The gap fell from +0.350 to +0.126, 1.97 pooled standard errors against a bar of 2, and 22 against 20 seeds extrapolate. No better choice of tick does this: the gap is there at every tick of the cycle. The tuned astrocyte is thus worse at any one tick and was not shown to be worse once its output is averaged over a cycle. Averaging helped the models that oscillate; it did not help those that settled, nor a variant whose oscillation had been damped. An earlier sign that the original, untuned astrocyte is better than LayerNorm once averaged did not hold on 20 fresh seeds (0.885 against 0.898, −0.24 pooled standard errors). When a recurrent model does not settle, we suggest averaging its output over a cycle before scoring it.

- **Ключевые утверждения** (новое поле, 2027):

> 1. Read at a single tick, astrocyte-like gain control did not extrapolate better than per-cell LayerNorm in any of our
>    predeclared comparisons on 5×5 and 7×7 mazes. With 30 fresh seeds per arm LayerNorm leads by 0.354 (5.83 pooled
>    standard errors; 21 against 3 seeds reach 0.9).
> 2. The astrocyte's answer oscillates with its activity. When the same kind of comparison reads the output averaged over 14
>    ticks, the gap falls from 0.350 to 0.126 (1.97 pooled standard errors against a bar of 2; 22 against 20 seeds). The
>    predeclared verdict is "gap not shown", which is not evidence that the arms are equal.
> 3. The single-tick gap of the tuned astrocyte is not an unlucky choice of tick: it is between 0.27 and 0.42 at each of 14
>    ticks, and averaging the accuracies instead of the outputs leaves it at 0.344.
> 4. Averaging recovers the answer in tuned models that keep oscillating (0.586 to 0.913) and changes little in models that
>    settled (0.434 to 0.453) or in a variant whose oscillation was damped (0.523 to 0.541). A predeclared check on 75 other
>    lattices agrees: the 23 oscillating ones gain 0.203, the 52 settled ones 0.014.
> 5. Removing the oscillation with a derivative term did not close the single-tick gap.
> 6. Retraining the same 30 seeds on another GPU platform moved neither arm's mean detectably, but 7 of 15 astrocyte and 6
>    of 15 LayerNorm seeds changed sides of 0.9.
> 7. An earlier sign that the original, untuned astrocyte beats LayerNorm once averaged did not hold on 20 fresh seeds: 0.885
>    against 0.898 (−0.24 pooled standard errors), 15 of 20 against 43 of 60 seeds. On 9×9 mazes, a secondary question declared
>    with it, the astrocyte was ahead (0.774 against 0.611, 2.62 pooled standard errors).

- **Место в научных планах автора** (новое поле, 2027). Это должны быть ваши слова, редакция просит одно-два предложения.
  Каркас: «Zhanibek Kassimov: This is my [first] research paper. I want to understand [what interests you], and this
  work is a step towards [what you want to do next].»
