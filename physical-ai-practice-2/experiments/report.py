"""Собирает CSV, график и сводку из завершённых журналов пяти запусков."""

import csv
import re
import shutil
from pathlib import Path
from statistics import median

from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
RUNS = {
    "baseline": 1001,
    "max_iters_500": 500,
    "box_target_strong": 1001,
    "qpos_strong": 1001,
    "gripper_box_zero": 1001,
}
NUMBER = r"-?\d+(?:\.\d+)?"
DEFAULT_SCALES = {
    "box_target": 8.0,
    "gripper_box": 4.0,
    "no_floor_collision": 0.25,
    "robot_target_qpos": 0.3,
}
SCALE_OVERRIDES = {
    "box_target_strong": {"box_target": 40.0},
    "qpos_strong": {"robot_target_qpos": 30.0},
    "gripper_box_zero": {"gripper_box": 0.0},
}


def load_run(name, iterations):
    train_log = (LOGS / f"{name}-train.log").read_text(encoding="utf-8")
    eval_log = (LOGS / f"{name}-eval.log").read_text(encoding="utf-8")
    if "Параллельных сред: 4096" not in train_log or not re.search(r"^Seed:\s+1$", train_log, re.M):
        raise ValueError(f"{name}: ожидались 4096 сред и seed 1")
    scales = DEFAULT_SCALES | SCALE_OVERRIDES.get(name, {})
    for key, weight in scales.items():
        match = re.search(rf"^{key}: ({NUMBER})$", train_log, re.M)
        if not match or float(match[1]) != weight:
            raise ValueError(f"{name}: ожидался вес {key} = {weight}")
    header = re.compile(r"Learning iteration (\d+)/(\d+)")
    sections = header.split(train_log)
    rewards = []
    for iteration, total, section in zip(sections[1::3], sections[2::3], sections[3::3]):
        if int(total) != iterations:
            raise ValueError(f"{name}: в журнале другое число итераций")
        reward = re.search(rf"Mean reward:\s*({NUMBER})", section)
        if reward:
            rewards.append((name, int(iteration), float(reward[1])))

    elapsed = re.search(r"Обучение завершено за (\d+) с", train_log)
    if not elapsed or not rewards or rewards[-1][1] != iterations - 1:
        raise ValueError(f"{name}: обучение не завершено")

    checkpoint = LOGS / name / f"model_{iterations - 1}.pt"
    video = LOGS / name / "evaluation.mp4"
    if not checkpoint.is_file() or not video.is_file():
        raise ValueError(f"{name}: отсутствует последний чекпоинт или видео")
    if f"Загрузка чекпоинта: logs/{name}/{checkpoint.name}" not in eval_log:
        raise ValueError(f"{name}: оценён другой чекпоинт")

    episodes = []
    pattern = (
        rf"Эпизод (\d+)/10: reward = ({NUMBER}), захват: ([✔✘]), "
        rf"успех: ([✔✘]) \(расстояние до цели = ({NUMBER}) м, threshold = 0\.05 м\)"
    )
    for episode, reward, grasp, success, distance in re.findall(pattern, eval_log):
        episode = int(episode)
        episodes.append((name, episode, 41 + episode, float(reward),
                         int(grasp == "✔"), int(success == "✔"), float(distance)))
    if [ep[1] for ep in episodes] != list(range(1, 11)) or "Готово!" not in eval_log:
        raise ValueError(f"{name}: оценка десяти эпизодов не завершена")

    grasps = sum(ep[4] for ep in episodes)
    successes = sum(ep[5] for ep in episodes)
    if f"Итого: захватов {grasps}/10, success rate = {successes}/10" not in eval_log:
        raise ValueError(f"{name}: итог оценки расходится с журналом эпизодов")
    median_distance = round(median(ep[6] for ep in episodes), 4)
    summary = (name, iterations, checkpoint.name, rewards[-1][2], successes,
               grasps, int(elapsed[1]), median_distance)
    return summary, rewards, episodes


def write_csv(name, header, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


def plot_results(summaries, rewards):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")
    for name in RUNS:
        _, iterations, values = zip(*(row for row in rewards if row[0] == name))
        axes[0].plot(iterations, values, label=name, linewidth=1.2)
    axes[0].set(xlabel="Итерация", ylabel="Средняя награда обучения",
                title="Награда по итерациям в шкале каждого запуска")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    names = [row[0].replace("_", "\n") for row in summaries]
    x = list(range(len(names)))
    axes[1].bar([i - 0.18 for i in x], [row[5] for row in summaries], 0.36, label="Подъём")
    axes[1].bar([i + 0.18 for i in x], [row[4] for row in summaries], 0.36, label="Успех")
    axes[1].set(xticks=x, xticklabels=names, ylim=(0, 10.8), yticks=range(0, 11, 2),
                ylabel="Эпизоды из 10", title="Оценка на одинаковых начальных условиях")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    fig.savefig(RESULTS / "comparison.png", dpi=150)
    plt.close(fig)


def write_summary(summaries, episodes):
    _, _, _, base_reward, base_success, _, base_time, _ = summaries[0]
    lines = [
        "# Результаты экспериментов", "",
        "| Запуск | Последний чекпоинт | Mean reward | Δ награды | SR | Δ SR, п. п. | Подъём | Время, с | Δ времени, с |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, _, checkpoint, reward, success, grasps, seconds, _ in summaries:
        lines.append(
            f"| `{name}` | [`{checkpoint}`](checkpoints/{name}/{checkpoint}) "
            f"| {reward:.2f} | {reward - base_reward:+.2f} | {success}/10 "
            f"| {(success - base_success) * 10:+d} | {grasps}/10 | {seconds} | {seconds - base_time:+d} |"
        )

    _, _, _, scale_reward, scale_success, _, scale_time, _ = summaries[1]
    lines.extend([
        "", "Дельты посчитаны относительно baseline.", "",
        "![Награда и оценка политики](comparison.png)", "",
        "## Сравнение с baseline", "",
        f"- **500 итераций.** Время составило {scale_time / base_time:.0%} от baseline. "
        f"При той же шкале награды разница составила {scale_reward - base_reward:+.2f}, "
        f"а разница SR составила {(scale_success - base_success) * 10:+d} п. п.",
    ])
    reward_terms = {
        "box_target_strong": (
            "Увеличенный вес поощряет положение и ориентацию куба около цели. "
            "Этот компонент включается после того, как захват впервые оказывается "
            "ближе 1.2 см к центру куба."
        ),
        "qpos_strong": (
            "Увеличенный вес поощряет суставные углы, близкие к исходной позе руки. "
            "Эта цель может конкурировать с движением к кубу и его переносом."
        ),
    }
    for name, _, _, reward, success, _, _, _ in summaries[2:4]:
        lines.append(
            f"- **{name}**. Разница награды {reward - base_reward:+.2f}, "
            f"разница SR {(success - base_success) * 10:+d} п. п. {reward_terms[name]}"
        )
    lines.extend(["", "## Поведение политики", ""])
    if (RESULTS / "observations.md").exists():
        lines.extend(["[Наблюдения по кадрам видео](observations.md)", ""])
    for name, _, _, _, success, grasps, _, distance in summaries:
        lifts_without_success = sum(ep[4] and not ep[5] for ep in episodes if ep[0] == name)
        successes_without_lift = sum(ep[5] and not ep[4] for ep in episodes if ep[0] == name)
        behavior = f"Куб поднимался в {grasps} из 10 эпизодов. Цель достигнута в {success} из 10."
        if lifts_without_success:
            behavior += f" В {lifts_without_success} эпизодах после подъёма куб остался за порогом успеха."
        if successes_without_lift:
            behavior += f" В {successes_without_lift} эпизодах цель достигнута без подъёма выше 0.2 м."
        lines.append(f"- **{name}**. {behavior} Медианное финальное расстояние {distance:.4f} м. "
                     f"[Видео](videos/{name}.mp4)")

    _, _, _, own_reward, own_success, _, _, _ = summaries[-1]
    reward_check = "подтвердилось" if own_reward < base_reward else "не подтвердилось"
    success_check = "подтвердилось" if own_success < base_success else "не подтвердилось"
    lines.extend([
        "", "## Самостоятельный эксперимент", "",
        f"Ожидание более низкой награды {reward_check} ({own_reward:.2f} против {base_reward:.2f}). "
        f"Ожидание более низкого SR {success_check} ({own_success}/10 против {base_success}/10).",
        "", "В `gripper_box_zero` из функции награды удалено поощрение за сближение с кубом. "
        "Поэтому изменение суммарной награды включает эффект новой шкалы и эффект изменения "
        "политики. SR и частота подъёма измеряются одинаково для всех запусков.",
        "", "Один seed обучения и десять оценочных эпизодов дают сравнение конкретных запусков. "
        "Один успешный эпизод меняет SR на 10 п. п.",
        "", "[Итоги CSV](summary.csv) · [Награда по итерациям](training.csv) · [Эпизоды оценки](episodes.csv)", "",
    ])
    (RESULTS / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    summaries, runs_rewards, runs_episodes = zip(*(load_run(*run) for run in RUNS.items()))
    rewards = [row for run in runs_rewards for row in run]
    episodes = [row for run in runs_episodes for row in run]

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "videos").mkdir(exist_ok=True)
    for name, _, checkpoint, *_ in summaries:
        checkpoint_dir = RESULTS / "checkpoints" / name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(LOGS / name / checkpoint, checkpoint_dir / checkpoint)
        shutil.copyfile(LOGS / name / "config.json", checkpoint_dir / "config.json")
        shutil.copyfile(LOGS / name / "evaluation.mp4", RESULTS / "videos" / f"{name}.mp4")
    write_csv("summary.csv",
              ("run", "iterations", "checkpoint", "train_mean_reward", "successes_of_10",
               "grasps_of_10", "train_seconds", "median_final_distance_m"), summaries)
    write_csv("training.csv", ("run", "iteration", "train_mean_reward"), rewards)
    write_csv("episodes.csv", ("run", "episode", "seed", "eval_reward", "lifted", "success",
                               "final_distance_m"), episodes)
    plot_results(summaries, rewards)
    write_summary(summaries, episodes)


if __name__ == "__main__":
    main()
