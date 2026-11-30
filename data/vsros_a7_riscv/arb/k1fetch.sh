# source me inside a K1 arbiter job: k1fetch <remote file> <local file>  -- gzip on the board, split into 256 KB parts,
# fetch each part with retries and md5 check (the K1 sshd drops transfers above ~0.5 MB), reassemble, gunzip.
k1fetch() {
  local rf=$1 lf=$2 S="$ARBITER_SSH" d; d=$(mktemp -d -p "$(dirname $lf)")
  $S "gzip -c $rf > $rf.gz && rm -f $rf.gzp.* && split -b 256K $rf.gz $rf.gzp. && md5sum $rf.gzp.* | sed 's#  .*/#  #' && md5sum < $rf.gz" > $d/MD5 || return 1
  local full; full=$(tail -1 $d/MD5 | cut -c1-32); head -n -1 $d/MD5 > $d/parts
  while read -r m p; do
    local ok=0
    for t in 1 2 3 4 5 6 7 8; do $S "cat $rf.gzp.${p##*.gzp.}" < /dev/null > $d/$p 2>/dev/null; [ "$(md5sum < $d/$p | cut -c1-32)" = "$m" ] && { ok=1; break; }; sleep 2; done
    [ $ok = 1 ] || { rm -rf $d; return 1; }
  done < $d/parts
  cat $(awk '{print "'$d'/"$2}' $d/parts) > $d/all.gz
  [ "$(md5sum < $d/all.gz | cut -c1-32)" = "$full" ] || { rm -rf $d; return 1; }
  gunzip -c $d/all.gz > $lf && rm -rf $d && $S "rm -f $rf.gz $rf.gzp.*"
}
