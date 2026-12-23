#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -eq 0 ]]; then
  set -- baseline max_iters_500 box_target_strong qpos_strong gripper_box_zero
fi

mkdir -p logs
for name in "$@"; do
  case "$name" in
    baseline) parameters=() ;;
    max_iters_500) parameters=(--max_iters 500) ;;
    box_target_strong) parameters=(--reward_scale box_target=40.0) ;;
    qpos_strong) parameters=(--reward_scale robot_target_qpos=30.0) ;;
    gripper_box_zero) parameters=(--reward_scale gripper_box=0.0) ;;
    *) printf 'Неизвестный эксперимент: %s\n' "$name" >&2; exit 2 ;;
  esac

  train_log="logs/$name-train.log"
  if [[ -e "$train_log" || -e "logs/$name" ]]; then
    if ! grep -q '^[[:space:]]*Обучение завершено за ' "$train_log"; then
      printf 'Незавершённый запуск: %s. Проверьте %s перед повтором.\n' "$name" "$train_log" >&2
      exit 1
    fi
  else
    printf 'Обучение: %s\n' "$name"
    python3 -u train.py --exp_name "$name" "${parameters[@]}" > "$train_log" 2>&1
  fi

  checkpoint=$(find "logs/$name" -maxdepth 1 -name 'model_*.pt' | sort -V | tail -n 1)
  if [[ ! -f "$checkpoint" ]]; then
    printf 'Не найден чекпоинт для %s\n' "$name" >&2
    exit 1
  fi

  evaluation_log="logs/$name-eval.log"
  video="logs/$name/evaluation.mp4"
  if [[ -s "$video" ]] && grep -q '^Готово!' "$evaluation_log"; then
    continue
  fi

  printf 'Оценка на десяти эпизодах: %s\n' "$name"
  python3 -u inference.py --checkpoint "$checkpoint" --episodes 10 --seed 42 \
    --record "$video" > "$evaluation_log" 2>&1
done
