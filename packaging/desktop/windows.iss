[Setup]
AppId=envman.Desktop.Preview
AppName=envman Desktop Preview
AppVersion=0.1.0
DefaultDirName={localappdata}\Programs\envman Desktop
DefaultGroupName=envman Desktop
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
OutputDir=..\..\artifacts
OutputBaseFilename=envman-desktop-windows-x64-setup
Compression=lzma2
SolidCompression=yes
UninstallDisplayIcon={app}\EnvmanDesktop.exe

[Files]
Source: "..\..\dist\EnvmanDesktop\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\envman Desktop"; Filename: "{app}\EnvmanDesktop.exe"
