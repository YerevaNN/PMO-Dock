#!/bin/bash
# Size a SLURM request from what past jobs actually used.
#
#   calibrate.sh <job-name-pattern> [days-back]      # days-back defaults to 30
#
# Prints each matching job's requested vs. used walltime and peak memory, the
# over-request ratio, and a suggested #SBATCH block from the worst case observed.
#
# Note: MaxRSS lives on step rows (.batch/.0), never on the job's main row, so this
# deliberately does NOT pass -X to sacct; it merges the step rows back onto the job.
#
# Examples:
#   calibrate.sh reinvent4
#   calibrate.sh max3 90
set -uo pipefail

PATTERN="${1:-}"
DAYS="${2:-30}"
if [[ -z "$PATTERN" ]]; then
  echo "usage: calibrate.sh <job-name-pattern> [days-back]   (days-back default 30)" >&2
  exit 2
fi

echo "Jobs matching '$PATTERN' in the last $DAYS days (user ${USER}):"
echo

sacct -u "$USER" --starttime "now-${DAYS}days" --noheader --parsable2 \
      --format=JobID,JobName,State,Elapsed,Timelimit,AllocCPUS,ReqMem,MaxRSS \
  | awk -F'|' -v pat="$PATTERN" '
    function tosec(t,   a, d, hms) {
      if (t == "" || t == "UNLIMITED" || t == "Partition_Limit") return 0
      d = 0
      if (t ~ /-/) { split(t, a, "-"); d = a[1]; t = a[2] }
      split(t, hms, ":")
      if (length(hms) == 3) return d*86400 + hms[1]*3600 + hms[2]*60 + hms[3]
      if (length(hms) == 2) return d*86400 + hms[1]*60 + hms[2]
      return d*86400
    }
    function tomb(m,   u, v) {            # "21788596K" / "20.78G" / "512M" -> MiB
      if (m == "" || m == "0") return 0
      u = substr(m, length(m), 1); v = substr(m, 1, length(m)-1) + 0
      if (u == "K") return v/1024
      if (u == "M") return v
      if (u == "G") return v*1024
      if (u == "T") return v*1048576
      return (m+0)/1048576
    }
    function hms(s) { return sprintf("%d:%02d:%02d", s/3600, (s%3600)/60, s%60) }
    {
      base = $1; sub(/\..*$/, "", base)       # 360856.batch -> 360856
      if ($1 ~ /\./) {                        # step row: only MaxRSS is useful
        r = tomb($8); if (r > rss[base]) rss[base] = r
        next
      }
      if ($2 !~ pat) next
      order[++n] = base
      name[base]=$2; state[base]=$3; el[base]=$4; lim[base]=$5; cpus[base]=$6; req[base]=$7
    }
    END {
      if (n == 0) { print "  (no matching jobs -- run one pilot and measure)"; exit }
      for (i = 1; i <= n; i++) {
        b = order[i]
        used = tosec(el[b]); l = tosec(lim[b])
        ratio = (used > 0 && l > 0) ? l/used : 0
        printf "  %-10s %-20s %-10s used %-11s of %-11s  cpus %-4s mem %-6s peak %-9s %s\n",
               b, substr(name[b],1,20), substr(state[b],1,10), el[b], lim[b], cpus[b], req[b],
               (rss[b] > 0 ? sprintf("%.1fG", rss[b]/1024) : "-"),
               (ratio >= 3 ? sprintf("<-- %.0fx over on time", ratio) : "")
        # Only COMPLETED jobs carry a usable runtime. The Elapsed of a killed job is a
        # censored lower bound -- the work ran at least that long before being killed,
        # not that long in total. Sizing from those inflates the request without limit:
        # the exact failure this script exists to prevent.
        # inflates the request without limit: the exact failure this script exists to stop.
        if (state[b] ~ /^COMPLETED/) {
          nc++
          if (used > maxt) maxt = used
          if (rss[b] > maxr) maxr = rss[b]
        } else {
          ncens++
        }
      }
      printf "\n  %d jobs: %d COMPLETED, %d censored (cancelled/timeout/failed).\n", n, nc, ncens
      if (ncens > 0)
        printf "  Censored jobs are EXCLUDED from the numbers below -- their Elapsed is a\n  lower bound, not a runtime.\n"
      if (nc == 0) {
        print  "\n  No COMPLETED job to size from. Every match was killed or failed, so this"
        print  "  history cannot tell you how long the work takes. Run one pilot that is"
        print  "  allowed to finish, then calibrate from it."
        exit
      }
      printf "\n  Worst COMPLETED runtime %s", hms(maxt)
      if (maxr > 0) printf ", peak RSS %.1f GiB", maxr/1024
      print ""
      t = maxt * 1.5
      if (t < 1800) t = 1800
      else if (t < 86400) t = int((t + 3599) / 3600) * 3600
      else t = int((t + 86399) / 86400) * 86400
      printf "\n  Suggested, for the SAME shape of job (1.5x time, 1.3x memory):\n"
      print  "    #SBATCH --partition=a100         # arubani: the only usable partition; omit --gres for CPU-only"
      printf "    #SBATCH --time=%s\n", hms(t)
      if (maxr > 0) printf "    #SBATCH --mem=%dG\n", int((maxr*1.3)/1024) + 1
      else          print  "    #SBATCH --mem=<no step accounting on these jobs; measure in a pilot>"
      print  "    #SBATCH --cpus-per-task=<threads actually used>"
      print  ""
      print  "  If the new job packs N processes where these packed M, scale first:"
      print  "    time ~ worst x ceil(runs/N) / ceil(runs/M)   mem ~ peak x N/M   cpus ~ per-proc x N"
    }'

echo
echo "Current queue on research:"
squeue -p research -h -o "%T" 2>/dev/null | sort | uniq -c | sed 's/^/  /' || echo "  (squeue unavailable)"
