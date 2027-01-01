#!/bin/bash
set -euo pipefail
umask 077
export ANDROID_SDK_ROOT=/opt/android-sdk ANDROID_HOME=/opt/android-sdk
export PATH="$ANDROID_SDK_ROOT/platform-tools:$ANDROID_SDK_ROOT/emulator:$ANDROID_SDK_ROOT/cmdline-tools/latest/bin:$PATH"
test -c /dev/kvm
test "$(cat /sys/class/net/lo/type)" = 772
test "$(ls -1 /sys/class/net | xargs)" = "eth0 lo"
python3 - <<'OFFLINE'
import socket
assert socket.getaddrinfo('::1',35379,socket.AF_INET6,socket.SOCK_STREAM,0,socket.AI_ADDRCONFIG)
for route in open('/proc/net/ipv6_route'):
    fields=route.split()
    if fields[0:2]==['0'*32,'00']:assert fields[-1]=='lo'
assert len(open('/proc/net/route').readlines())==1
OFFLINE
mkdir -p /tmp/android_world/app_data
shopt -s nullglob
for item in /aw/apk/*.apk /aw/assets/*.apk /aw/assets/*.obf;do ln -s "$item" /tmp/android_world/app_data/;done
if [[ ! -f "$ANDROID_SDK_ROOT/emulator/package.xml" ]];then
  # The project installed the official emulator from its zip. Register the
  # exact bundled revision inside this ephemeral SDK for avdmanager.
  test -x "$ANDROID_SDK_ROOT/emulator/emulator"
  grep -qx 'Pkg.Revision=36.2.12' "$ANDROID_SDK_ROOT/emulator/source.properties"
  cat >"$ANDROID_SDK_ROOT/emulator/package.xml" <<'XML'
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<ns2:repository xmlns:ns2="http://schemas.android.com/repository/android/common/01" xmlns:ns3="http://schemas.android.com/repository/android/generic/01">
<localPackage path="emulator" obsolete="false">
<type-details xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:type="ns3:genericDetailsType"/>
<revision><major>36</major><minor>2</minor><micro>12</micro></revision>
<display-name>Android Emulator</display-name>
</localPackage>
</ns2:repository>
XML
fi
if [[ ! -e /root/.android/avd/AW33.ini ]];then
 echo no | avdmanager create avd --name AW33 --device 'pixel_6' --package 'system-images;android-33;google_apis;x86_64' --force
fi
grep -E 'hw.device.name|hw.lcd.height|hw.lcd.width|image.sysdir|abi.type' /root/.android/avd/AW33.avd/config.ini
exec emulator -avd AW33 -no-snapshot -no-window -no-boot-anim -no-audio -camera-back emulated -camera-front emulated -gpu swiftshader_indirect -grpc 8554 -port 5554 -memory 4096 -cores 2 -partition-size 4096 -timezone UTC -accel on
