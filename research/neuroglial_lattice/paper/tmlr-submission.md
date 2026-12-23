# Подача статьи 1 в TMLR: что готово и что нужно от автора

*Составлено 2026-12-14 по страницам TMLR: [Author guide](https://jmlr.org/tmlr/author-guide.html),
[Editorial policies](https://jmlr.org/tmlr/editorial-policies.html),
[Editorial board](https://jmlr.org/tmlr/editorial-board.html). Перед подачей ещё раз сверьтесь с ними:
правила меняются.*

## Сроки

- **Сделано 23 декабря:** проверка на 30 сидах закончена, вердикт `confirmed` (LayerNorm 0.891, астроцит 0.536).
- **Сделано 23 декабря:** статья и дополнительные материалы собраны, анонимность проверена.
- **Подача:** до 4 января.

## Что уже готово

- PDF по официальному шаблону TMLR, анонимный (`tmlr/main.pdf`). TMLR требует именно его стилевой файл.
  Ограничения по страницам нет, но слишком длинная статья задерживает рецензирование. У нас 17 страниц.
- Дополнительные материалы: ZIP, анонимизированный, с проверкой по списку запрещённых строк
  (`make_supplement.py`). Лимит TMLR — 100 МБ, только PDF или ZIP. Сейчас 73.2 МБ, вместе с прогонами
  проверки.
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
- **Препринт на arXiv**, если выкладываем: блок `\author` в `tmlr/main.tex` (режим `[preprint]`), с полным
  официальным названием на английском.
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

### 6. Квота

У TMLR есть ограничение на число подач на автора. Одна подача в него укладывается.

## День вердикта: порядок действий (выполнено 23 декабря, кроме чтения статьи автором)

После последнего прогона или 31 декабря в 23:59, из папки `research/neuroglial_lattice`:

1. `python -m nglattice.confirm decide runs/confirm/fits --stage-b runs/tuning-stage-b` — вердикт. До этого
   момента результаты никто не открывает.
2. `python paper/build.py … --confirm runs/confirm/fits` — таблица, рисунок и числа.
3. `python paper/apply_verdict.py runs/confirm/fits/confirmation.json` — вставляет в статью заранее написанный
   текст этого вердикта. При `reversed` скрипт отказывается: статью переписываем вручную.
4. Сверить по записям прогонов версии программ, число прогонов на Lightning и число потерь.
5. Текст вердикта для короткого журнала в `paper/build/verdict.md`, затем `make_supplement.py … --verdict`.
6. Собрать PDF, проверить анонимность, прочитать статью целиком.

## Поля формы: готовы, можно копировать

- **Название:** Slow Astrocyte-like Gain Control Does Not Outperform LayerNorm in a 3D Recurrent Lattice: Five
  Predeclared Experiments on Maze Extrapolation
- **Ключевые слова (черновик):** recurrent neural networks; normalization; LayerNorm; astrocytes; glia;
  neuro-inspired machine learning; extrapolation; algorithmic reasoning; negative results; preregistration;
  reproducibility
- **TL;DR:** In a 3D recurrent lattice, slow astrocyte-like gain control keeps activity bounded but does not
  extrapolate better than LayerNorm in any predeclared comparison; a confirmation with 30 fresh seeds per arm
  shows the same gap.
- **Дополнительные материалы:** `build/supplement.zip`, 73.2 МБ, анонимность проверена.
- **Аннотация** (числа совпадают с PDF):

> A recurrent lattice in which every cell exchanges signals with its 26 neighbours in three dimensions needs a mechanism that keeps its activity bounded, especially when it is run for longer than it was trained. We replace per-cell LayerNorm with slow, territorial gain control modelled on astrocytes and test it on a maze-path task built to reward "thinking longer", in five experiments whose decision rules were committed to a version-controlled log before their runs. Astrocytes kept the lattice stable but did not extrapolate better than LayerNorm in any predeclared comparison. On held-out mazes LayerNorm led by +0.225 (2.75 pooled standard errors, 15 seeds per arm), and tuning the astrocyte's time-constant bound and territory size did not close the gap (+0.317, 2.91 pooled standard errors on fresh seeds and mazes). Removing the astrocyte's oscillation with a derivative term did not improve extrapolation, the progressive loss of Bansal et al. (2022) improved every arm without changing their order, and on 7×7 mazes the instability that motivated a regulator disappeared. Margins at 15 seeds per arm are fragile: outcomes vary widely across seeds, the tuning verdict rests largely on five seeds that did poorly, and retraining the held-out comparison's seeds on another GPU platform kept its means but left the gap at 1.88 pooled standard errors, short of the bar fixed in advance. A predeclared confirmation with 30 fresh seeds per arm and fresh mazes found the tuned astrocyte behind LayerNorm again, both on means (difference +0.354, 5.83 pooled standard errors) and on the number of seeds that extrapolate (21 of 30 against 3 of 30). Trained on 5×5 mazes, no arm exceeded 0.66 exact-match on 9×9 mazes; the Deep Thinking recall network, trained on our task with the same budget, extrapolated to 0.805 ± 0.026, below the lattice with LayerNorm. We report the negative result and the procedure that kept the comparisons honest.
