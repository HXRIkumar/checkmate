#!/bin/zsh
# The one locked run on session 2 (docs/REAL_FOOTAGE.md): the frozen real system and, for the
# "before", the simulator-tuned v1.3 code (git worktree private/wt-v13 at tag sim-frozen-v1.3)
# with the v6 detector. Same clips, same pre-registered labels, same scorer.
#
#   zsh tools/run_locked_test.sh configs/real-v1.toml
#
# Refuses to run if the code or the config has uncommitted changes, or if a result exists.
set -e
cd "$(dirname "$0")/.."
config=${1:?usage: run_locked_test.sh CONFIG}
if [ -n "$(git status --porcelain checkmate "$config")" ]; then
  echo "commit checkmate/ and $config first: the test runs a frozen system" >&2
  exit 1
fi
out=private/results/real-test
if [ -e $out/new ] || [ -e $out/v13 ]; then
  echo "$out already holds a locked run; it is never repeated" >&2
  exit 1
fi
mkdir -p $out
git rev-parse HEAD > $out/commit.txt
shasum -a 256 private/holdout/*/truth.json private/holdout/*/plan.json > $out/label-hashes.txt
python=$PWD/.venv/bin/python
$python -m checkmate evaluate private/holdout --split holdout --methods scan-only,learned \
  --config "$config" --out $out/new > $out/new.log 2>&1 &
new=$!
(
  cd private/wt-v13
  $python -m checkmate evaluate ../holdout --split holdout --methods learned \
    --config ../../configs/mac-coreml-v6.toml --out ../results/real-test/v13
) > $out/v13.log 2>&1 &
old=$!
wait $new
wait $old
echo "done: $out/new/REPORT.md and $out/v13/REPORT.md"
