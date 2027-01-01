#!/bin/bash
set -euo pipefail
umask 077
work=$(mktemp -d)
cd "$work"
sdk=/opt/android-sdk
bt=$sdk/build-tools/34.0.0
lib=$sdk/platforms/android-34/android.jar
mkdir classes
javac -source 8 -target 8 -classpath "$lib" -d classes /src/Desk.java
"$bt/aapt2" link -I "$lib" --manifest /src/AndroidManifest.xml -o base.apk
"$bt/d8" --min-api 29 --lib "$lib" --output . classes/org/rlvb/desk/*.class
"$bt/aapt" add base.apk classes.dex
"$bt/zipalign" -f 4 base.apk desk.apk
export DESK_PASS=$(python3 -c "import secrets; print(secrets.token_hex(16))")
keytool -genkeypair -keystore ephemeral.p12 -alias local -storepass "$DESK_PASS" -keypass "$DESK_PASS" -keyalg RSA -keysize 2048 -validity 30 -dname CN=DeskOffline
"$bt/apksigner" sign --ks ephemeral.p12 --ks-pass env:DESK_PASS --out /out/desk.apk desk.apk
"$bt/apksigner" verify /out/desk.apk
"$bt/aapt" dump permissions /out/desk.apk
sha256sum /out/desk.apk
