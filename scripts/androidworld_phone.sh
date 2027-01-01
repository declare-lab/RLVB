#!/usr/bin/env bash
# Start an isolated Android 13 phone on the Linux KVM host.
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")/../benchmarks/androidworld_exploration" && pwd)
action=${1:-help}
i=${AW_SLOT:-0}
[[ "$i" =~ ^([0-9]|[12][0-9])$ ]] || { echo 'Expected AW_SLOT 0 to 29' >&2; exit 2; }
name=aw-exploration-$i
net=$name-lan
label=org.rlvb.exploration
owned() {
    [[ $(docker inspect --type "$1" -f "{{index $2.Labels \"$label\"}}" "$3") == "$name" ]]
}
case "$action" in
    stop)
        if docker container inspect "$name" >/dev/null 2>&1; then
            owned container .Config "$name"
            docker stop --time 30 "$name"
        fi
        if docker network inspect "$net" >/dev/null 2>&1; then
            owned network '' "$net"
            docker network rm "$net"
        fi
        exit 0 ;;
    build|start) ;;
    *) echo 'Usage: androidworld_phone.sh build|start|stop' >&2; exit 2 ;;
esac
data=$(cd "${AW_DATA:?Set AW_DATA to the local phone data directory}" && pwd)
image=$(docker image inspect "${AW_IMAGE:?Set AW_IMAGE to the local Android SDK image}" --format '{{.Id}}')
if [[ $action == build ]]; then
    out=$(mktemp -d "$data/build.XXXXXXXX")
    docker run --rm --pull=never --network none -v "$src/desk:/src:ro" -v "$out:/out" \
        --user "$(id -u):$(id -g)" -e HOME=/tmp --entrypoint /bin/bash "$image" /src/build.sh
    ln "$out/desk.apk" "$data/desk.apk"
    sha256sum "$data/desk.apk"
    exit 0
fi
exec 8>"$data/slot-$i.lock"
flock -n 8
[[ -r /dev/kvm && -w /dev/kvm ]]
for storage in "$data" "$src" "$(docker info --format '{{.DockerRootDir}}')"; do
    case $(findmnt -n -o FSTYPE -T "$storage") in
        ext4|xfs|btrfs|zfs) ;;
        *) echo "Expected local disk for $storage" >&2; exit 1 ;;
    esac
done
test -s "$data/desk.apk"
test -s "$data/python/pydub/__init__.py"
test -s "$data/source/android_world/registry.py"
test -s "$data/x86_64/system.img"
grep -qx 'AndroidVersion.ApiLevel=33' "$data/x86_64/source.properties"
(cd "$data" && sha256sum --quiet -c "$src/assets.sha256")
if docker container inspect "$name" >/dev/null 2>&1; then
    echo "$name already exists" >&2
    exit 1
fi
if ! docker network inspect "$net" >/dev/null 2>&1; then
    docker network create --driver bridge --internal --ipv6 --ipv4=false \
        --subnet "fd27:1228:854:$i::/64" --label "$label=$name" \
        -o com.docker.network.bridge.gateway_mode_ipv6=isolated \
        -o com.docker.network.bridge.enable_icc=false "$net"
fi
owned network '' "$net"
format='{{.Internal}} {{.EnableIPv6}} {{.EnableIPv4}} {{index .Options "com.docker.network.bridge.gateway_mode_ipv6"}} {{index .Options "com.docker.network.bridge.enable_icc"}} {{len .Containers}}'
[[ $(docker network inspect -f "$format" "$net") == 'true true false isolated false 0' ]]
mounts=()
for dir in apk assets source python; do
    mounts+=(-v "$data/$dir:/aw/$dir:ro")
done
docker run --pull=never --rm -d --name "$name" --network "$net" --device /dev/kvm \
    --label "$label=$name" --cpus 3 --memory 11g --pids-limit 850 --security-opt no-new-privileges \
    --log-opt max-size=32m --log-opt max-file=2 "${mounts[@]}" \
    -v "$src/phone:/aw/control:ro" -v "$src/boot.sh:/aw/boot.sh:ro" \
    -v "$data/x86_64:/opt/android-sdk/system-images/android-33/google_apis/x86_64:ro" \
    -e PYTHONPATH=/aw/control:/aw/source:/aw/python -e PYTHONDONTWRITEBYTECODE=1 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONHASHSEED=1 \
    -e "AW_SLOT=$i" -e "DESK_SHA256=$(sha256sum "$data/desk.apk" | cut -d' ' -f1)" \
    --workdir /aw --entrypoint /bin/bash "$image" /aw/boot.sh
phone() { docker exec "$name" "$@"; }
docker cp "$data/desk.apk" "$name:/tmp/aworders28.apk"
for attempt in {1..160}; do
    if phone timeout 6 adb shell getprop sys.boot_completed 2>/dev/null | grep -q 1; then break; fi
    [[ $(docker inspect -f '{{.State.Running}}' "$name") == true ]]
    sleep 2
done
phone bash -ec '
    test "$(adb shell getprop sys.boot_completed | tr -d "\r")" = 1
    adb root
    timeout 60 adb wait-for-device
    test "$(adb shell getprop ro.build.version.sdk | tr -d "\r")" = 33
    for setting in window_animation_scale transition_animation_scale animator_duration_scale; do
        adb shell settings put global "$setting" 0
    done
    adb shell settings put system screen_off_timeout 7200000
    adb shell input keyevent KEYCODE_WAKEUP
    adb shell wm dismiss-keyguard'
phone python3 -Bu /aw/control/ready.py
phone python3 -Bu /aw/control/verify.py
phone adb install -r /tmp/aworders28.apk
phone adb shell settings put global heads_up_notifications_enabled 0
phone adb shell cmd statusbar collapse
phone python3 -Bu /aw/control/fixture.py
docker exec -d "$name" bash -c 'exec python3 -Bu /aw/control/server.py >/tmp/phone.log 2>&1'
for attempt in {1..90}; do
    if phone test -S /tmp/awchecks28.sock; then
        echo "Ready $name"
        exit 0
    fi
    sleep 2
done
phone tail -30 /tmp/phone.log >&2
exit 1
