#!/usr/bin/env bash

memory=$(( {{ memory }} * 8 ))  # MegaWords -> MegaBytes

echo "Running {{ case_dir }}: {{ corr }}"
echo qmolpro -n 1 -m ${memory}M -t {{ runtime }}:00 -d {{ disk_space }} {{ input_file }}
