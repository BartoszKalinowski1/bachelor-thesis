#!/bin/bash
# Run a bash script on an ICM login node through the user's open SSH connection.
#   bash icm_bash.sh <<'EOS' ... EOS               # heredoc on Topola's login node (host alias icm)
#   ICM_HOST=rysy bash icm_bash.sh <<'EOS' ... EOS # the same on Rysy
#   bash icm_bash.sh script.sh                     # a local script file
# The login shell on ICM is tcsh, so commands are always fed to `bash -l` on stdin.
# The script arrives on stdin: give any remote command that reads stdin `< /dev/null`.
# Exit code 3 means there is no open connection: the user has to run `ssh icm` themselves.
set -u
HOST="${ICM_HOST:-icm}"
if ! ssh -O check "$HOST" 2>/dev/null; then
  echo "NO OPEN CONNECTION to '$HOST'. Ask the user to run 'ssh -fN $HOST' in their own terminal" >&2
  echo "(icm: key passphrase + OTP; rysy: icm first, then the ICM password)." >&2
  echo "Never ask for or type the password or the OTP code, and do not retry: failed logins can lock the account." >&2
  exit 3
fi
PRE='export PATH=$HOME/.local/bin:$PATH UV_PYTHON_PREFERENCE=only-managed; '
if [ $# -ge 1 ]; then
  { echo "$PRE"; cat "$1"; } | ssh -o BatchMode=yes "$HOST" bash -l -s
else
  { echo "$PRE"; cat; } | ssh -o BatchMode=yes "$HOST" bash -l -s
fi
