#!/bin/bash
# Official code at pinned commits, then our recorded compatibility patch (CoMM only).   bash fetch_official.sh <target folder>
set -e; T=${1:?}; H=$(cd "$(dirname "$0")" && pwd); mkdir -p "$T"; cd "$T"
get() { [ -d "$2" ] || git clone -q "https://github.com/$1.git" "$2"; git -C "$2" checkout -q "$3"; echo "$2 $(git -C "$2" rev-parse HEAD)"; }
get pliang279/FactorCL FactorCL 0f9f7403b3764ba9faf9ee3247358bdd719f688c
get pliang279/MultiBench MultiBench 49f9be224f342de005b7f001281f33df4301eb22
get Duplums/CoMM CoMM f1fc87f889892ac6d61ee31659e0f1c46c249d58
git -C CoMM diff --quiet && git -C CoMM apply "$H/patches/comm_mosei_extension.patch" && echo "patch applied"; git -C CoMM diff --stat
