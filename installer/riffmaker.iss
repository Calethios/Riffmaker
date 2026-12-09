; Riffmaker installer (Inno Setup 6). Build with installer\build.bat, which first copies exactly the
; files that are on GitHub into installer\stage (nothing private from the developer's PC).
; The installer itself is small: Python, its packages, Forge and the AI models are downloaded during setup
; by installer\setup.ps1, which the user can see working in a console window.

#define AppVersion GetEnv("RIFF_VERSION")
#if AppVersion == ""
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{6C1F3B2E-7A41-4D3C-9E55-2B8E0F4A7D19}
AppName=Riffmaker
AppVersion={#AppVersion}
AppPublisher=Calethios
AppPublisherURL=https://github.com/Calethios/Riffmaker
DefaultDirName={sd}\Riffmaker
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=output
OutputBaseFilename=Riffmaker-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
LicenseFile=stage\LICENSE.md
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayName=Riffmaker
; the big downloads land in the install folder: needs a lot of room
ExtraDiskSpaceRequired=6000000000

[Messages]
WelcomeLabel2=This installs Riffmaker [ver], which makes music videos for your own songs on this PC.%n%nYou need Windows 10/11, an NVIDIA graphics card (12 GB recommended) and lots of free disk space. Most parts are downloaded during setup, so keep the internet on. It can take an hour or more.

[Types]
Name: "standard"; Description: "Standard (picture maker, DreamShaper, story AI)"
Name: "full"; Description: "Everything (all picture AIs, story AI, moving shots, character trainer)"
Name: "custom"; Description: "Choose myself"; Flags: iscustom

[Components]
Name: "core"; Description: "Riffmaker + Python (about 6 GB download)"; Types: standard full custom; Flags: fixed
Name: "forge"; Description: "Picture maker: Stable Diffusion Forge + DreamShaper XL (needed)"; Types: standard full custom; Flags: fixed
Name: "forge\new"; Description: "Download and install it (about 12 GB)"; Types: standard full custom; Flags: exclusive; ExtraDiskSpaceRequired: 12000000000
Name: "forge\existing"; Description: "I already have Forge (choose its folder on the next page)"; Flags: exclusive
Name: "realvis"; Description: "RealVisXL picture AI: photo look, cinematic and black & white horror (7 GB)"; Types: full; ExtraDiskSpaceRequired: 7000000000
Name: "animagine"; Description: "Animagine XL picture AI: dark anime look, slower (7 GB)"; Types: full; ExtraDiskSpaceRequired: 7000000000
Name: "ollama"; Description: "Story AI (Ollama + gemma3): interview, storyboard, picture check (recommended)"; Types: standard full
Name: "ollama\new"; Description: "Download and install Ollama + the story AI (about 11 GB)"; Types: standard full; Flags: exclusive; ExtraDiskSpaceRequired: 11000000000
Name: "ollama\existing"; Description: "I already have Ollama (only the story AI model is downloaded, 8 GB)"; Flags: exclusive; ExtraDiskSpaceRequired: 8000000000
Name: "framepack"; Description: "Moving shots (FramePack): the biggest part"; Types: full
Name: "framepack\new"; Description: "Download and install it (about 45 GB)"; Types: full; Flags: exclusive; ExtraDiskSpaceRequired: 45000000000
Name: "framepack\existing"; Description: "I already have FramePack (choose its folder on the next page)"; Flags: exclusive
Name: "lora"; Description: "Character trainer (LoRA): keeps a character the same in every shot (6 GB)"; Types: full; ExtraDiskSpaceRequired: 6000000000

[Files]
Source: "stage\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Dirs]
Name: "{app}\projects"; Flags: uninsneveruninstall

[Icons]
Name: "{autodesktop}\Riffmaker"; Filename: "{app}\Start Riffmaker.bat"; WorkingDir: "{app}"
Name: "{userprograms}\Riffmaker\Riffmaker"; Filename: "{app}\Start Riffmaker.bat"; WorkingDir: "{app}"
Name: "{userprograms}\Riffmaker\Repair Riffmaker"; Filename: "{app}\installer\repair.bat"; WorkingDir: "{app}"
Name: "{userprograms}\Riffmaker\Riffmaker manual (PDF)"; Filename: "{app}\Riffmaker Manual.pdf"
Name: "{userprograms}\Riffmaker\How to use (short)"; Filename: "{app}\HOW TO USE.txt"

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\setup.ps1"" {code:SetupArgs}"; WorkingDir: "{app}"; StatusMsg: "Downloading and installing the parts (a console window shows the progress)..."; Flags: waituntilterminated
Filename: "{app}\Start Riffmaker.bat"; Description: "Start Riffmaker now"; Flags: postinstall nowait skipifsilent shellexec

[UninstallDelete]
; what setup downloaded into the Riffmaker folder (your projects folder is kept)
Type: filesandordirs; Name: "{app}\venv"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\tools\uv"
Type: filesandordirs; Name: "{app}\tools\lora-trainer"
Type: files; Name: "{app}\tools\7zr.exe"
Type: filesandordirs; Name: "{app}\components"
Type: filesandordirs; Name: "{app}\models"
Type: filesandordirs; Name: "{app}\loras"
Type: filesandordirs; Name: "{app}\logs"
Type: filesandordirs; Name: "{app}\downloads"
Type: files; Name: "{app}\riffmaker_settings.json"
Type: files; Name: "{app}\components_installed.json"

[Code]
var
  ForgePage, FramePackPage, OllamaPage: TInputDirWizardPage;

procedure InitializeWizard;
begin
  ForgePage := CreateInputDirPage(wpSelectComponents, 'Your Forge', 'Where is Stable Diffusion WebUI Forge?',
    'Choose the Forge folder: the one that has run.bat, environment.bat and the webui folder in it. ' +
    'Riffmaker adds one small fix to it (a backup of the original file is kept) and the models it needs.',
    False, '');
  ForgePage.Add('');
  OllamaPage := CreateInputDirPage(ForgePage.ID, 'Your Ollama', 'Where is Ollama installed?',
    'Choose the folder that has ollama.exe in it.', False, '');
  OllamaPage.Add('');
  OllamaPage.Values[0] := ExpandConstant('{localappdata}\Programs\Ollama');
  FramePackPage := CreateInputDirPage(OllamaPage.ID, 'Your FramePack', 'Where is FramePack?',
    'Choose the FramePack folder: the one that has run.bat and the system and webui folders in it. ' +
    'Missing video models are downloaded into it.', False, '');
  FramePackPage.Add('');
  // for silent installs and tests: /FORGEDIR="..." /OLLAMADIR="..." /FRAMEPACKDIR="..."
  ForgePage.Values[0] := ExpandConstant('{param:FORGEDIR|}');
  if ExpandConstant('{param:OLLAMADIR|}') <> '' then OllamaPage.Values[0] := ExpandConstant('{param:OLLAMADIR|}');
  FramePackPage.Values[0] := ExpandConstant('{param:FRAMEPACKDIR|}');
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := False;
  if PageID = ForgePage.ID then Result := not WizardIsComponentSelected('forge\existing');
  if PageID = OllamaPage.ID then Result := not WizardIsComponentSelected('ollama\existing');
  if PageID = FramePackPage.ID then Result := not WizardIsComponentSelected('framepack\existing');
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = ForgePage.ID) and not FileExists(AddBackslash(ForgePage.Values[0]) + 'webui\webui.bat') then begin
    MsgBox('That folder doesn''t look like Forge (no webui\webui.bat in it).', mbError, MB_OK);
    Result := False;
  end;
  if (CurPageID = OllamaPage.ID) and not FileExists(AddBackslash(OllamaPage.Values[0]) + 'ollama.exe') then begin
    MsgBox('There is no ollama.exe in that folder.', mbError, MB_OK);
    Result := False;
  end;
  if (CurPageID = FramePackPage.ID) and not FileExists(AddBackslash(FramePackPage.Values[0]) + 'system\python\python.exe') then begin
    MsgBox('That folder doesn''t look like FramePack (no system\python\python.exe in it).', mbError, MB_OK);
    Result := False;
  end;
end;

function SetupArgs(Param: String): String;
var
  Parts: String;
begin
  Parts := 'forge,dreamshaper,face_finder,person_finder';
  if WizardIsComponentSelected('realvis') then Parts := Parts + ',realvis';
  if WizardIsComponentSelected('animagine') then Parts := Parts + ',animagine';
  if WizardIsComponentSelected('ollama') then Parts := Parts + ',ollama';
  if WizardIsComponentSelected('framepack') then Parts := Parts + ',framepack';
  if WizardIsComponentSelected('lora') then Parts := Parts + ',lora_trainer';
  Result := '-Parts "' + Parts + '"';
  if WizardSilent then Result := Result + ' -NoPause';
  if WizardIsComponentSelected('forge\existing') then
    Result := Result + ' -ForgeDir "' + ForgePage.Values[0] + '"';
  if WizardIsComponentSelected('ollama\existing') then
    Result := Result + ' -OllamaExe "' + AddBackslash(OllamaPage.Values[0]) + 'ollama.exe"';
  if WizardIsComponentSelected('framepack\existing') then
    Result := Result + ' -FramePackDir "' + FramePackPage.Values[0] + '"';
end;
