# Physical AI. Практика 2 — обучение PandaPickCube

Рука Franka Panda учится в MuJoCo Playground захватывать куб, поднимать его и перемещать в заданную точку. Политика обучается алгоритмом PPO из RSL-RL.

[Результаты пяти экспериментов](results/README.md) · [Гипотеза самостоятельного эксперимента](experiments/hypothesis.md)

## Условия экспериментов

| Запуск | Единственное изменение относительно baseline | Итерации | Последний чекпоинт |
|---|---|---:|---|
| `baseline` | Штатные параметры | 1001 | `model_1000.pt` |
| `max_iters_500` | Уменьшено число итераций | 500 | `model_499.pt` |
| `box_target_strong` | `box_target` с 8.0 до 40.0 | 1001 | `model_1000.pt` |
| `qpos_strong` | `robot_target_qpos` с 0.3 до 30.0 | 1001 | `model_1000.pt` |
| `gripper_box_zero` | `gripper_box` с 4.0 до 0.0 | 1001 | `model_1000.pt` |

Во всех запусках — 4096 параллельных сред, 40 шагов на среду за итерацию, seed 1 для среды и PyTorch. Каждый запуск обучается с нуля на NVIDIA GeForce RTX 3070. Параметр `--reward_scale` меняет вес только в среде обучения.

| Параметр | Штатное значение | Где задаётся |
|---|---:|---|
| `learning_rate` | 0.001 | Конфигурация PPO из `manipulation_params.rsl_rl_config()`, расписание `adaptive` |
| `num_envs` | 4096 на CUDA | `device_utils.default_num_envs()`, флаг `--num_envs` |
| `max_iters` | 1001 | `train.py`, флаг `--max_iters` |
| `gripper_box` | 4.0 | `registry.get_default_config("PandaPickCube").reward_config.scales` |

### Измерения

- **Mean reward** — последнее значение `Mean reward` в журнале RSL-RL, средняя суммарная награда 100 недавних завершённых эпизодов обучения. При смене весов меняется сама шкала награды.
- **Success rate (SR)** — доля из десяти оценочных эпизодов, в которых финальное евклидово расстояние от куба до цели меньше 0.05 м. Оценка использует штатную среду и одинаковые последовательные seed 42–51 для всех политик.
- **Подъём** — измерительный признак захвата из учебного скрипта. Эпизод засчитывается, если куб хотя бы раз поднялся выше 0.2 м.
- **Время** — длительность вызова `runner.learn()`, включая компиляцию на первом проходе и сохранение чекпоинтов. Оценка и запись видео измеряются отдельно от обучения.

## Как повторить

Команды выполняются в GPU-контейнере из каталога проекта.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false bash experiments/run.sh
python3 experiments/report.py
```

Скрипт запускает обучение и оценку последней модели для каждого опыта. Для отдельного опыта можно передать имя, например `bash experiments/run.sh qpos_strong`. Журналы, параметры PPO, чекпоинты и записи оценки появляются в `logs/`. Полный протокол сохраняется в `results/`.

Оценку можно повторить с приложенным чекпоинтом, например `python3 inference.py --checkpoint results/checkpoints/baseline/model_1000.pt --episodes 10 --seed 42 --record logs/recheck.mp4`.

Среда запусков — Docker, MuJoCo Playground 0.1.0, MuJoCo и MuJoCo MJX 3.5.0, JAX 0.6.2, PyTorch 2.14.1+cu130 и RSL-RL 6.1.0. Для сборки GPU-контейнера используется `environment/Dockerfile`. Материалы MuJoCo Menagerie загружаются библиотекой при первом запуске.

Основа проекта — [учебный репозиторий Практикума](https://git.sourcecraft.dev/practicum/ap-physicalai-1), ревизия `70ea0fe`.
