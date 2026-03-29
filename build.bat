@echo off
call "E:\ss\learning college\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 (
    echo ERROR: vcvarsall failed
    exit /b 1
)
echo === MSVC environment loaded ===
where cl
where nmake

cd /d "D:\project graduation"
if not exist build mkdir build
cd build

echo === Running CMake ===
"D:\matlab\bin\win64\cmake\bin\cmake.exe" .. -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl 2>&1
if errorlevel 1 (
    echo ERROR: cmake configure failed
    exit /b 1
)

echo === Building ===
nmake 2>&1
if errorlevel 1 (
    echo ERROR: build failed
    exit /b 1
)

echo === BUILD SUCCESS ===
