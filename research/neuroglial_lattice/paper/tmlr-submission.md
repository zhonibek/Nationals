# Подача объединённой статьи в TMLR: что готово и что нужно от автора

*Составлено 2026-12-14 по страницам TMLR: [Author guide](https://jmlr.org/tmlr/author-guide.html),
[Editorial policies](https://jmlr.org/tmlr/editorial-policies.html),
[Editorial board](https://jmlr.org/tmlr/editorial-board.html). Перед подачей ещё раз сверьтесь с ними:
правила меняются.*

> Обновлено 27 декабря под объединённую статью (`tmlr/merged.tex`). Прежняя редакция этих заметок, для отдельной статьи 1, лежит в
> коммите `8c8547b`, сама статья 1 в `ffda359`.

## Сроки

- **Приём открывается 4 января 2027** ([главная страница TMLR](https://jmlr.org/tmlr/)). Действуют правила 2027 года, см. ниже.
- **Готово 27 декабря:** все опыты, текст (12 страниц без литературы и приложений), дополнение, повторный поиск похожих работ, поля формы.
- **Осталось автору:** прочитать статью целиком, подготовиться к вопросам, решить о названии и о взносе.
- **Подача:** после 12 января.

## Правила TMLR с января 2027

Источники: блог TMLR, [1 декабря](https://blog.tmlr.org/2026/towards-more-ambitious-and-responsible-research/) и
[15 декабря](https://blog.tmlr.org/2026/a-few-more-policy-updates-for-2027/).

- **Взнос 20 долларов за подачу**, идёт OpenReview. Не возвращается, даже если статью отклонят без рецензии. Решает и
  платит автор.
- **Имена раскрываются в любом случае**, и при отказе, и при отзыве статьи (для подач с 2027 года).
- **Без рецензии отклоняют больше половины подач.** Планка выше: статья должна быть заметно серьёзнее учебного проекта.
  Журнал поощряет дополнения, например интерактивную визуализацию.
- **Одна из рецензий пишется ИИ** и проверяет только обоснованность ([июль 2026](https://blog.tmlr.org/)). С августа журнал строже
  смотрит на ясность текста.
- **Возможно интервью с автором.** Часть авторов попросят ответить под видеозапись на вопросы о своей статье: что
  сделано, почему выбраны такие методы, что означают результаты. Готовиться по разделу 9
  руководств: `ru-guide.md` для смысла, `en-guide.md` для ответов вслух по-английски.
- **Поле «ключевые утверждения».** Список главных утверждений, он публичен и должен совпадать со статьёй. Готов ниже.
- **Поле «место в научных планах автора».** Одно-два предложения от первого лица. Публикуется, когда раскрывают имена.
- **Квота** теперь скользящая, 365 дней. Одна подача в неё укладывается.

## Что уже готово

- PDF по официальному шаблону TMLR, анонимный (`tmlr/merged.pdf`). TMLR требует именно его стилевой файл.
  Ограничения по страницам на сайте нет, но слишком длинная статья задерживает рецензирование. У нас 31 страница: 12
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
  `paper/build/preprint/` (`preprint.pdf` и `arxiv-source.zip`), с вашим именем и полным названием университета. Пока эта команда
  собирает статью 1, под объединённую её надо переделать.
- **Финальная версия после принятия:** то же, режим `[accepted]`.
- **Посты и объявления о статье:** название университета.

Нельзя только в одном месте: в анонимном PDF для рецензентов. Там правила двойного слепого рецензирования
запрещают любые следы автора и организации, поэтому `\author` скрыт шаблоном. Это не забывание, а требование
журнала.

**Название** (как в OpenReview): Innotech — University of Innovation & Technology, Powered by ASU®.

**Факультет и место:** Faculty of Cybersecurity, Almaty, Kazakhstan. Всё это уже вписано в блок `\author` в
`tmlr/merged.tex`; в анонимном PDF оно не видно (проверено 27 декабря).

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
  что каждое утверждение вам понятно и вы готовы его защищать. Для этого есть руководства `ru-guide.md` и
  `en-guide.md`, с 27 декабря они описывают объединённую статью. Word-версии собирает `python paper/make_guides_docx.py`.
- **Раскрытие помощи ИИ.** Упоминать ли её в благодарностях, решаете вы. Правила этого не требуют, но и не
  запрещают.

### 5. Двойная подача и препринт

- Статью нельзя одновременно подавать в другой рецензируемый архивный журнал или на конференцию. Воркшопы без
  трудов и arXiv разрешены.
- Препринт на arXiv можно выложить в любое время, анонимно или с именем. Но в версии для TMLR не должно быть
  ссылки на версию с именем.
- Первая подача в cs.LG требует
  поручительства (endorsement) от автора, который там уже публиковался: запросить его нужно заранее. Решаете вы.

### 6. Квота

У TMLR есть ограничение на число подач на автора, с 2027 года скользящее, за 365 дней. Одна подача в него укладывается.

## День подачи: порядок действий

1. Ещё раз открыть страницы TMLR и блог: правила 2027 года новые и могут уточняться.
2. `sh paper/build_all.sh`: числа, таблицы и PDF. Скрипт остановится, если число разойдётся с вердиктом.
3. `sh paper/build_supplement.sh`: дополнение с полным списком коммитов.
4. Сверить поля ниже с PDF.
5. Заполнить форму на OpenReview. Взнос и отправку делает автор.

## Поля формы: готовы, можно копировать

*Обновлено 27 декабря для объединённой статьи. Числа взяты из тех же файлов, что и в PDF.*

- **Название** (рабочее, последнее слово за вами): The Last Step and the Blank Start: Two Assumptions That Decide Which Recurrent Network Wins
- **Ключевые слова:** recurrent neural networks; evaluation; normalization; LayerNorm; limit cycles; path independence; changing input;
  astrocytes; neuro-inspired machine learning; algorithmic reasoning; negative results; reproducibility
- **TL;DR** (249 знаков):

> Reading only the last step and starting only from a blank state decided which regulator won in our recurrent maze solvers. LayerNorm leads there; when the maze changes mid-run, astrocyte-like gain control recovers and most LayerNorm networks do not.

- **Дополнительные материалы:** `build/supplement.zip`, 68 МБ, анонимность проверена. Перед подачей собрать ещё раз.
- **Аннотация** (1981 знаков, совпадает с PDF):

> Recurrent networks that solve harder problems by iterating longer are usually scored in one way: start from a blank state, run a fixed number of steps, read the last one. This assumes that the answer is steady where it is read, and that it does not depend on the state the network started from. We show that each assumption can decide a comparison between architectures. In a small 3D recurrent lattice trained on maze paths we compare per-cell LayerNorm with slow, territorial gain control modelled on astrocytes. Read at fixed steps, LayerNorm wins, also in a confirmation with 30 fresh seeds per arm (5.83 pooled standard errors). But the astrocyte's answer oscillates, and once the output is averaged over a cycle neither arm was shown to be ahead. We then replace the maze while the network runs and keep its state. Networks that see their input at every step have been reported to recover from this (Bansal et al., 2022). Ours see it at every step too, and with LayerNorm most do not recover: on networks that we had not looked at, LayerNorm solves 0.386 of the new mazes and the astrocyte 0.843 (6.2 pooled standard errors); networks trained on a second platform give 0.310 and 0.975. The usual score gives no warning: of 58 LayerNorm networks at 0.9 or more, 10 stay there. Part of the cause is how many cells share one normalization. With its mean and variance taken over 32 cells instead of one, LayerNorm solves 0.830 of the new mazes. In the other direction, at the second attempt and with the maze replaced earlier, an astrocyte that sees only one cell solves 0.099 where the original solves 0.993. Rules were fixed before the runs, and we report what failed: the oscillation was not shown to cause the robustness, a known training loss was not shown to help, and going on from an old state did not halve the cost of starting again. We suggest two additions to the usual test: average the output over a cycle, and start from the state that another problem left behind.

- **Ключевые утверждения** (новое поле, 2027). Журнал пишет, что расхождение списка со статьёй может стать причиной отказа, поэтому
  при любой правке статьи сверять их заново:

> 1. Read at the last step from a blank state, LayerNorm extrapolates better than the tuned astrocyte-like regulator: 0.891 ± 0.029 against
>    0.536 ± 0.053 with 30 fresh seeds per arm, 5.83 pooled standard errors; 21 of 30 against 3 of 30 networks reach 0.9.
> 2. Averaged over 14 ticks, about one cycle, the gap between the same 60 networks falls from 0.350 to 0.126, 1.97 pooled standard
>    errors against a bar of 2. The predeclared verdict is "gap not shown", which is not evidence that the two are equal.
> 3. When every maze is replaced under the running network and the state is kept, networks with the original astrocyte solve 0.843 ± 0.055 of
>    the new mazes and networks with LayerNorm 0.386 ± 0.048 (6.2 pooled standard errors). On networks trained on another platform it is
>    0.975 ± 0.008 against 0.310 ± 0.092 (7.2).
> 4. The usual score gives no warning of this: of 58 LayerNorm networks at 0.9 or more, 10 stay there after the change (counted
>    after the verdicts).
> 5. Part of the cause is how many cells share one normalization. LayerNorm with one mean and variance for 32 cells instead of one solves
>    0.830 ± 0.053 of the new mazes, against 0.383 ± 0.046 (6.3 pooled standard errors), and no price is shown in the usual test. It does not
>    repair the failure completely.
> 6. The other direction agrees. With the maze replaced after T ticks, an astrocyte that sees one cell and has no diffusion solves 0.099 ± 0.068 of
>    the new mazes, the original 0.993 ± 0.002. This was the second attempt; the first gave no answer because the networks had lost their
>    answer before the maze changed.
> 7. Not shown: that the oscillation is what lets the astrocyte recover; that the progressive loss, a known remedy, helps LayerNorm here
>    (0.429 ± 0.090 against 0.383 ± 0.046); that going on from an old state costs less than half of starting again.
> 8. All of this holds for one family of mazes and one small lattice. We do not claim that LayerNorm fails in recurrent networks in general.

- **Место в научных планах автора** (новое поле, 2027). Это должны быть ваши слова, одно-два предложения.
  Каркас: «Zhanibek Kassimov: This is my [first] research paper. I want to understand [what interests you], and this
  work is a step towards [what you want to do next].»
