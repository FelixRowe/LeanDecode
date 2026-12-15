@echo off
rem Run in an x64 Native Tools Command Prompt with CMake and Ninja available.
cmake -S build\msrc\engine -B build\ms -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CONVERSATION_TESTS=ON -DSTRATA_NATIVE_EXPERTS=OFF -DSTRATA_BUILD_Q2_FIXED40=ON
if errorlevel 1 exit /b 1
cmake --build build\ms --target expert_multi_test expert_parity -j 1
if errorlevel 1 exit /b 1
set "FLAGS=/nologo /Ibuild\msrc\engine\include /Ibuild\msrc\engine\src\kernels\cpu /DSTRATA_Q6K_EXPERTS=1 /O2 /Ob2 /MD /EHsc /DNDEBUG /std:c++20 /utf-8"
cl %FLAGS% /c runner.cpp /Fobuild\runner.obj
if errorlevel 1 exit /b 1
for %%i in (0 1 2) do (
  cl %FLAGS% /arch:AVX512 /c build\v%%i.cpp /Fobuild\v%%i.obj
  if errorlevel 1 exit /b 1
  link /nologo build\runner.obj build\v%%i.obj build\ms\strata_kernels_cpu.lib /out:build\run%%i.exe
  if errorlevel 1 exit /b 1
)
link /nologo build\runner.obj build\ms\strata_kernels_cpu.lib /out:build\final2.exe
