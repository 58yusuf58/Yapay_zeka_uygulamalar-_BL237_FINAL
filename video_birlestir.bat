@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul

echo ========================================================================
echo   BILGEM AI — YouTube Tanitim Videosu Birlestirici (OBS + ses.mp3 + SRT)
echo ========================================================================
echo.

pushd "%~dp0"

:: 1) FFmpeg kontrolu
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [HATA] ffmpeg PATH uzerinde bulunamadi!
    echo Lutfen FFmpeg kurun: winget install Gyan.FFmpeg
    pause
    popd
    exit /b 1
)

:: 2) Ses dosyasi kontrolu (varsayilan: ses.mp3)
set "AUDIO_FILE=ses.mp3"
if not exist "%AUDIO_FILE%" (
    if exist "ses.wav" (
        set "AUDIO_FILE=ses.wav"
    ) else if exist "ses.m4a" (
        set "AUDIO_FILE=ses.m4a"
    ) else (
        echo [HATA] Bu klasorde 'ses.mp3' dosyasi bulunamadi!
        echo Lutfen video_senaryo.md metnini kaydedip bu klasore 'ses.mp3' olarak koyun.
        pause
        popd
        exit /b 1
    )
)

:: 3) Altyazi dosyasi kontrolu (varsayilan: altyazi.srt)
set "SUB_FILE=altyazi.srt"
if not exist "%SUB_FILE%" (
    echo [HATA] Bu klasorde 'altyazi.srt' dosyasi bulunamadi!
    pause
    popd
    exit /b 1
)

:: 4) OBS video dosyasini belirle (parametre / surukle-birak VEYA en yeni OBS kaydi)
set "VIDEO_FILE=%~1"
if "%VIDEO_FILE%"=="" (
    echo [BILGI] Video parametresi verilmedi; en guncel OBS kaydi araniyor...
    for /f "delims=" %%F in ('powershell -NoProfile -Command "$dirs = @((Join-Path $env:USERPROFILE 'Videos'), (Get-Location).Path); $files = foreach ($d in $dirs) { if (Test-Path $d) { Get-ChildItem -Path $d -File | Where-Object { $_.Extension -in '.mkv','.mp4','.flv','.ts','.mov' -and $_.Name -notlike 'BILGEM_AI_Tanitim_Final*' } } }; $latest = $files | Sort-Object LastWriteTime -Descending | Select-Object -First 1; if ($latest) { $latest.FullName }"') do (
        set "VIDEO_FILE=%%F"
    )
)

if "%VIDEO_FILE%"=="" (
    echo [HATA] OBS video kaydi bulunamadi!
    echo Cozum: OBS video dosyasini (.mkv veya .mp4) dogrudan 'video_birlestir.bat' ustune surukleyip birakin
    echo        veya su sekilde calistirin: video_birlestir.bat "OBS_VIDEO_YOLU.mkv"
    pause
    popd
    exit /b 1
)

if not exist "%VIDEO_FILE%" (
    echo [HATA] Belirtilen video dosyasi bulunamadi: "%VIDEO_FILE%"
    pause
    popd
    exit /b 1
)

set "OUT_FILE=BILGEM_AI_Tanitim_Final.mp4"

echo [VIDEO]   "%VIDEO_FILE%"
echo [SES]     "%AUDIO_FILE%"
echo [ALTYAZI] "%SUB_FILE%"
echo [CIKTI]   "%OUT_FILE%"
echo.
echo [ISLEM] Video + ses.mp3 + gomulu Turkce altyazi birlestiriliyor...
echo.

ffmpeg -y ^
  -i "%VIDEO_FILE%" ^
  -i "%AUDIO_FILE%" ^
  -map 0:v:0 -map 1:a:0 ^
  -vf "subtitles=%SUB_FILE%:charenc=UTF-8:force_style='FontName=Arial,FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H88000000,BorderStyle=3,Outline=1,Shadow=0,MarginV=26'" ^
  -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p ^
  -c:a aac -b:a 192k -ar 48000 ^
  -movflags +faststart ^
  -shortest ^
  "%OUT_FILE%"

if errorlevel 1 (
    echo.
    echo [HATA] FFmpeg birlestirme sirasinda hata olustu.
    pause
    popd
    exit /b 1
)

echo.
echo ========================================================================
echo [TAMAM] YouTube'a hazir video olusturuldu: %~dp0%OUT_FILE%
echo ========================================================================
popd
pause
exit /b 0
