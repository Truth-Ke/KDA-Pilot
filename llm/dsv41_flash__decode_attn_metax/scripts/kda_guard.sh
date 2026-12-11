# Source from build.sh, validate.sh and benchmark.sh.
require_kda_stage() {
  stage=$1 run_id=$2 log_name=${3:-$1}
  case "$run_id" in run_dev*) return 0 ;; esac
  if [ "${KDA_STAGE:-}" != "$stage" ]; then
    echo "formal run $run_id requires: kda.py run --stage $stage" >&2
    exit 6
  fi
  case "${KDA_LOG_DIR:-}" in
    */runs/"$run_id"/"$log_name") ;;
    *) echo "KDA_LOG_DIR does not end with runs/$run_id/$log_name" >&2; exit 6 ;;
  esac
}
