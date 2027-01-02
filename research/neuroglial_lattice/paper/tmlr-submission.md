# Подача статьи в TMLR: что готово и что нужно от автора

*Составлено 2026-12-14 по страницам TMLR: [Author guide](https://jmlr.org/tmlr/author-guide.html),
[Editorial policies](https://jmlr.org/tmlr/editorial-policies.html),
[Editorial board](https://jmlr.org/tmlr/editorial-board.html). Перед подачей ещё раз сверьтесь с ними:
правила меняются.*

> Обновлено 28 декабря под новую, упрощённую статью (`tmlr/listen.tex`). Прежняя, объединённая статья это `tmlr/merged.tex`, заметки к ней лежат в
> коммите `b9828eb`.

## Сроки

- **Приём открывается 4 января 2027** ([главная страница TMLR](https://jmlr.org/tmlr/)). Действуют правила 2027 года, см. ниже.
- **Готово 29 декабря:** причина провала, проверка на судоку и на чужих сетях, разбор глазами рецензента и правки по нему, текст (11 страниц без литературы и приложений), разборы.
- **Готово 2 января:** «лекарства» при обучении, они в статье. **Ждём:** LayerNorm в чужой архитектуре (два прогона на Kaggle). После них заполнить последние пустые места статьи и собрать дополнение.
- **Осталось автору:** прочитать статью целиком, подготовиться к вопросам, решить о названии и о взносе.
- **Подача:** когда всё это готово. После 4 января подавать можно в любое время, спешить некуда.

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
  сделано, почему выбраны такие методы, что означают результаты. Готовиться по разделу 8
  русского разбора: `ru-guide.md` для смысла, `en-guide.md` для ответов вслух по-английски.
- **Поле «ключевые утверждения».** Список главных утверждений, он публичен и должен совпадать со статьёй. Готов ниже.
- **Поле «место в научных планах автора».** Одно-два предложения от первого лица. Публикуется, когда раскрывают имена.
- **Квота** теперь скользящая, 365 дней. Одна подача в неё укладывается.

## Что уже готово

- PDF по официальному шаблону TMLR, анонимный (`tmlr/listen.pdf`). TMLR требует именно его стилевой файл.
  Ограничения по страницам на сайте нет, но слишком длинная статья задерживает рецензирование. У нас 56 страниц: 12
  основного текста (это предел обычной подачи), остальное — литература и приложения. Подробности первых одиннадцати проверок с 28 декабря лежат
  в архиве отдельным файлом `earlier.pdf` (13 страниц), в статье осталась короткая сводка и таблица всех проверок.
- Дополнительные материалы: ZIP, анонимизированный, с проверкой по списку запрещённых строк
  (`sh paper/build_supplement.sh`). Лимит TMLR — 100 МБ, только PDF или ZIP. Черновик архива новой статьи весит 93 МБ, веса
  «лекарств» в него не входят; окончательный собрать после последних двух прогонов.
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
  `paper/build/preprint/` (`preprint.pdf` и `arxiv-source.zip`), с вашим именем и полным названием университета. С 28 декабря
  она собирает новую статью и останавливается, пока в тексте есть незаполненные места.
- **Финальная версия после принятия:** то же, режим `[accepted]`.
- **Посты и объявления о статье:** название университета.

Нельзя только в одном месте: в анонимном PDF для рецензентов. Там правила двойного слепого рецензирования
запрещают любые следы автора и организации, поэтому `\author` скрыт шаблоном. Это не забывание, а требование
журнала.

**Название** (как в OpenReview): Innotech — University of Innovation & Technology, Powered by ASU®.

**Факультет и место:** Faculty of Cybersecurity, Almaty, Kazakhstan. Всё это уже вписано в блок `\author` в
`tmlr/listen.tex`; в анонимном PDF оно не видно (проверено 28 декабря).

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
  `en-guide.md`, с 28 декабря они описывают новую статью. Word-версии собирает `python paper/make_guides_docx.py`.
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

## Поля формы: черновик новой статьи

*Обновлено 2 января, после «лекарств», для новой, упрощённой статьи (`tmlr/listen.tex`). Числа взяты из тех же файлов, что и в PDF. Места с пометкой
[WAITS FOR RESULTS] заполнятся после последних двух прогонов; до этого форму не отправлять.*

- **Название** (рабочее, последнее слово за вами): Too Quiet to Be Read: Why Recurrent Maze Solvers Can Miss the Next Problem
- **Ключевые слова:** recurrent neural networks; normalization; LayerNorm; evaluation; path independence; changing input; algorithmic reasoning;
  recursive reasoning models; neuro-inspired machine learning; negative results; reproducibility
- **TL;DR** (247 знаков, предел 250):

> Recurrent solvers trained from a blank state often miss the next problem if the state is kept, and the usual test does not notice. Their input is too quiet, and training never asks. 1,000 more steps that do ask repair three published solvers, too.

- **Дополнительные материалы:** `build/supplement.zip`. Собрать после последней проверки, предел 100 МБ (черновик весит 93 МБ; веса «лекарств» и веса сетей судоку после дообучения оставлены за бортом, их контрольные суммы в записях).
- **Аннотация** (2223 знака, совпадает с PDF):

> A recurrent solver works on a problem by repeating one step, and it is trained and tested from a blank state. What happens if the next problem arrives while it is still running? We train small 3D lattices of recurrent cells to find paths in mazes. With LayerNorm in each cell they solve 0.90 of the mazes from a blank state, but only 0.38 of the same mazes when each follows another one, although they see their maze at every step. Their usual score gives no warning. The next maze gets in only in part, because the input is quiet next to the network's own activity. Clearing the two layers that receive the input brings back 0.73 of the loss, and clearing the other four 0.02. A louder maze brings back 0.69, an equally loud third maze 0.05. The loudness of the input can be measured in the usual test, and it ranks these networks by how they do on the next maze (rank correlation 0.76). On the mazes it depends on how many cells are normalized together: when 32 cells share one mean and variance, the input is louder, and LayerNorm solves 0.83 of the next mazes. An input that is kept loud in training helps, too: 0.64 with a maze four times as large, 0.78 with the input normalized apart. On sudoku, networks of the same kind take the next puzzle, until we make their input quiet. With a board one sixteenth as large they solve 0.93 of the puzzles from a blank state and none after another one. They go on showing the last solution, until the next board is made loud. [WAITS FOR RESULTS] Of four published maze solvers one fails, and so do all 7 published sudoku solvers that we could reproduce, with 5 to 27 million weights. These solve 0.55 to 0.86 of the puzzles from their usual start and 0.00 to 0.06 after another one. Most of them show the last solution, too, and for 4 even a much louder board is not enough. But training never asks for the next problem. After 1,000 more steps in which half of the problems start from the state that another one left, three of these solvers take 0.60 to 0.68 of the next puzzles and 10 of our lattices 0.97 of the next mazes; if all start as usual, next to nothing changes. Lattices trained so from the beginning solve 0.98. All decision rules were written down before the runs.

- **Ключевые утверждения** (новое поле, 2027). Журнал пишет, что расхождение списка со статьёй может стать причиной отказа, поэтому
  при любой правке статьи сверять их заново:

> 1. Recurrent maze solvers with LayerNorm per cell lose the next maze if their state is kept: from a blank state they solve 0.893, after another maze 0.386 ± 0.048 (54 networks not looked at before); on networks trained on a second platform 0.310 ± 0.092. The usual score gives no warning: of 75 networks 58 reach 0.9 or more, and 10 of these stay there (counted after the verdicts). Not every solver fails: the architecture of Bansal et al. (2022), trained on the same mazes with their recipe, goes from 0.840 ± 0.024 to 0.798 ± 0.056 (4 networks, too few for a verdict).
> 2. The next maze is read only in part. Clearing the two layers that receive the input brings back 0.726 ± 0.058 of the loss, clearing the other four 0.016 ± 0.008. The new maze four times as loud for 16 steps brings back 0.691 ± 0.056, a third maze played the same way 0.045 ± 0.030. In the failing networks 0.76 of the changed walls reach the two entrance layers, against 0.93 in the others (descriptive).
> 3. On 5×5 mazes the loudness of the input, measured in the usual test, goes with the score on the next maze: rank correlation 0.76 over 54 networks, against 0.07 for the usual score; 0.60 over 15 networks of the second platform. It ranks the networks and does not separate the failing ones cleanly. On 7×7 mazes this could not be shown (0.38 over 22 networks of five kinds).
> 4. On the mazes, how many cells are normalized together sets the loudness, and with it how often the next maze is missed. With one mean and variance for 32 cells instead of one, loudness is 0.60 instead of 0.32 and the networks solve 0.830 ± 0.053 of the next mazes instead of 0.383 ± 0.046 (6.3 pooled standard errors), at no price that we could show in the usual test. An astrocyte-like regulator that sees 32 cells also copes; one that sees a single cell does not (0.099 ± 0.068 against 0.993 ± 0.002, at the second attempt).
> 5. The usual training does not ask for the next maze, and it is enough to ask. Ten trained networks that miss it were trained for 1,000 more steps, a tenth of their first training, on the same mazes in the same order. If half of the batches start from the state that the batch before left, 0.97 ± 0.01 of the loss comes back, and no price is shown in the usual test; if all start from a blank state, 0.03 ± 0.02. After it the networks no longer keep their answer once the maze is gone (descriptive). On sudoku, training from used states from the beginning cost a part of the usual score (0.888 ± 0.018 against 0.956 ± 0.003); on mazes it did not. Of 20 fresh networks trained so from the beginning all take the next maze (0.980 ± 0.004 against 0.383 ± 0.046, 12.8 pooled standard errors), and they are better in the usual test, too (0.980 against 0.903). Two other changes to training show that a quiet input is a cause and not only a sign: with a maze four times as large from the beginning 20 networks solve 0.643 ± 0.082 of the next mazes, with the input normalized apart from the recurrent signal 0.778 ± 0.062. But 18 of these 40 stay below 0.9, so a loud input is not enough for every network.
> 6. A quiet input causes the failure on a second task, sudoku. With the usual recipe networks of the same kind do not fail there (0.956 ± 0.003 from a blank state, 0.898 ± 0.006 after another puzzle). Trained and tested with a board one quarter as large, networks from the same seeds solve 0.946 ± 0.004 and 0.757 ± 0.012; with one sixteenth, 0.930 ± 0.009 and none. The last go on showing the previous solution (the old digit in 0.98 of the cells in which the two solutions differ, descriptive). They let go if the new board is 16 times as large for 16 steps, as large as with the usual recipe: 0.94 ± 0.01 of the loss comes back, against 0.00 ± 0.00 after an equally large third puzzle. That normalizing more cells together makes the input louder is shown on the mazes only.
> 7. Of 11 published networks that we could reproduce, 8 fail on the next puzzle: one of four maze solvers and all 7 sudoku solvers (0.55 to 0.86 from their usual start, 0.00 to 0.06 after another puzzle). A much louder board is not enough for 4 of these; 6 of 8 go on showing the last solution, as our own networks with the quietest board do. The one maze solver that fails keeps the goal of the old maze in 183 of 185 mazes.
> 8. What is missing in these networks is the demand, too. Three published sudoku solvers, of each kind (HRM, TRM with attention, TRM with a token-mixing MLP) the one that had lost the most, were trained for 1,000 more steps by the public code of their authors. If the state is left as it is half of the time when a new puzzle comes in, they solve 0.598, 0.676 and 0.652 of 512 next puzzles, against none before; if it is always cleared, at most 0.008. The share of the loss that comes back is 1.10 (1.03 to 1.18), 0.96 (0.92 to 1.01) and 0.76 (0.72 to 0.81). One of the three then solves fewer puzzles from its usual start (0.656, against 0.832 in the control). Our own sudoku networks with a quarter of the board get back 0.78 ± 0.05 of their loss at a price of 0.022 ± 0.007, those with a sixteenth 0.53 ± 0.07 at a price of 0.307 ± 0.062; by our rule the first are repaired and the second only helped. Noise of the same size in place of the used state, a known recipe (Anil et al., 2022), is enough for one of the three published solvers (0.768 of the next puzzles) and not for the other two (none of 512), and it gives our ten lattices back 0.52 ± 0.08 of their loss instead of 0.97; all of them then solve about as many problems from noise as from their usual start (descriptive), so a test from random states does not show the failure. One trained copy per network and arm.
> 9. Limits. Each of the 41 failing networks is freed by something that makes the new maze louder, and if it is louder on its whole way up, 0.88 ± 0.03 of all the loss comes back. But loudness does not say everything. The networks that further training repairs are little louder than before (0.38 instead of 0.29) and solve more than other networks of that loudness. On larger mazes, 7×7, LayerNorm loses less, 0.140 ± 0.062 of its score instead of 0.584 ± 0.097 (five networks against 15), although its input is not shown to be louder (0.352 ± 0.021 against 0.327 ± 0.019); we do not know why. Quiet cells are a small part of the difference in loudness between the two kinds of LayerNorm (0.12, from 0.08 to 0.16, in an exchange of activity between trained networks). Further training of published networks was tried on sudoku only, and noise in place of used states in one size.

- **Место в научных планах автора** (новое поле, 2027). Это должны быть ваши слова, одно-два предложения.
  Каркас: «Zhanibek Kassimov: This is my [first] research paper. I want to understand [what interests you], and this
  work is a step towards [what you want to do next].»
