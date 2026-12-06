#!/usr/bin/env bash
# Prepare a CMSIS_5 checkout (commit 60b4f2e) for the MCU builds:
#   1. apply mcu/patches/cmsis5-60b4f2e.patch;
#   2. copy the reuse kernels in mcu/cmsis5_overlay/ into the checkout;
#   3. remove the single-file CMSIS-DSP "amalgamation" sources (e.g. BasicMathFunctions.c,
#      which #includes every arm_*.c of its folder); mbed-cli compiles every .c file under
#      a --source folder, so they would define each DSP function twice.
#
# Usage:
#   git clone https://github.com/ARM-software/CMSIS_5.git && git -C CMSIS_5 checkout 60b4f2e
#   mcu/scripts/setup_cmsis5.sh CMSIS_5
set -euo pipefail

if [ $# -ne 1 ]; then
  echo "usage: $0 /path/to/CMSIS_5" >&2
  exit 1
fi
CMSIS="$1"
HERE="$(cd "$(dirname "$0")/.." && pwd)"   # .../mcu

head=$(git -C "$CMSIS" rev-parse --short=7 HEAD 2>/dev/null || echo unknown)
if [ "$head" != "60b4f2e" ]; then
  echo "warning: $CMSIS is at $head, expected 60b4f2e" >&2
fi

git -C "$CMSIS" apply "$HERE/patches/cmsis5-60b4f2e.patch"
cp -R "$HERE/cmsis5_overlay/CMSIS/." "$CMSIS/CMSIS/"

DSP="$CMSIS/CMSIS/DSP/Source"
for f in \
  BasicMathFunctions/BasicMathFunctions.c BasicMathFunctions/BasicMathFunctionsF16.c \
  BayesFunctions/BayesFunctions.c BayesFunctions/BayesFunctionsF16.c \
  CommonTables/CommonTables.c CommonTables/CommonTablesF16.c \
  ComplexMathFunctions/ComplexMathFunctions.c ComplexMathFunctions/ComplexMathFunctionsF16.c \
  ControllerFunctions/ControllerFunctions.c \
  DistanceFunctions/DistanceFunctions.c DistanceFunctions/DistanceFunctionsF16.c \
  FastMathFunctions/FastMathFunctions.c FastMathFunctions/FastMathFunctionsF16.c \
  FilteringFunctions/FilteringFunctions.c FilteringFunctions/FilteringFunctionsF16.c \
  InterpolationFunctions/InterpolationFunctions.c InterpolationFunctions/InterpolationFunctionsF16.c \
  MatrixFunctions/MatrixFunctions.c MatrixFunctions/MatrixFunctionsF16.c \
  QuaternionMathFunctions/QuaternionMathFunctions.c \
  SVMFunctions/SVMFunctions.c SVMFunctions/SVMFunctionsF16.c \
  StatisticsFunctions/StatisticsFunctions.c StatisticsFunctions/StatisticsFunctionsF16.c \
  SupportFunctions/SupportFunctions.c SupportFunctions/SupportFunctionsF16.c \
  TransformFunctions/TransformFunctions.c TransformFunctions/TransformFunctionsF16.c
do
  rm -f "$DSP/$f"
done

echo "CMSIS_5 prepared in $CMSIS"
