#!/usr/bin/env bash
# Shared configuration loader for start.sh and stop.sh.
#
# Source this file, then call:
#   deepriver_load_config <project_dir> <config_file> <tool_name>
#
# Sources an optional DEEPRIVER_BASE_CONFIG first, then the selected config
# file, then the untracked config/deepriver.local.env overlay. Every file is
# sourced with `set -a`, so later files override earlier ones and the values
# are exported to parsed/launched child processes.

deepriver_load_config() {
  local project_dir="$1" config_file="$2" tool="${3:-start.sh}"
  if [[ ! -r "$config_file" ]]; then
    echo "$tool: configuration not found: $config_file" >&2
    return 2
  fi

  local base_config
  base_config="$(sed -n 's/^DEEPRIVER_BASE_CONFIG=//p' "$config_file" | head -n1 | tr -d '"')"
  if [[ -n "$base_config" ]]; then
    case "$base_config" in
      /*) ;;
      *) base_config="$project_dir/$base_config" ;;
    esac
    if [[ -r "$base_config" ]]; then
      set -a
      # shellcheck source=/dev/null
      source "$base_config"
      set +a
    else
      echo "$tool: base configuration not readable: $base_config" >&2
      return 2
    fi
  fi

  set -a
  # shellcheck source=/dev/null
  source "$config_file"
  set +a

  local local_config="$project_dir/config/deepriver.local.env"
  if [[ -r "$local_config" ]]; then
    set -a
    # shellcheck source=/dev/null
    source "$local_config"
    set +a
  fi
}
