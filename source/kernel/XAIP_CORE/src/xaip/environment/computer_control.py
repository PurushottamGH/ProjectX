"""Streamed owner-workspace operations with authenticated process recovery.

The caller owns the target exclusively during a transaction. This is a checked
filesystem facade, not a hostile concurrent-writer or sudden-power-loss boundary.
Only manifests stay in memory; originals and replacements use streamed blobs.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import hmac
import inspect
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import time
import uuid
import base64
import math
import re
import subprocess
import wave
import sys
import threading
import socket
import ssl
import http.client
import tarfile
import io
import functools
from contextlib import contextmanager

from xaip.kernel.kernel import normalize_auth_key


_CHUNK = 256 * 1024
_LIMITS = {"max_bytes": 1024 ** 3, "max_files": 10000, "max_recovery_bytes": 2 * 1024 ** 3}
_DOCS = {".md", ".txt", ".rst", ".pdf", ".doc", ".docx", ".odt", ".rtf"}
_DATA = {".csv", ".tsv", ".jsonl", ".ndjson", ".xlsx", ".xls", ".parquet"}
_CONFIGS = {".json", ".ini", ".cfg", ".toml", ".yaml", ".yml", ".xml"}
_KEY_NAMES = {".brain-key"}
_GENERATED = {"structure_manifest.json", "cleanup_summary.md"}
_PROJECT_MARKERS = {"pyproject.toml", "setup.py", "setup.cfg", "package.json", "cargo.toml", "__init__.py"}
_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$"}
_DEVICES.update(f"{prefix}{number}" for prefix in ("com", "lpt") for number in "123456789¹²³")
_SPEECH_RECOGNIZER_ID = 'MS-2057-80-DESK'


# System.Speech is an installed Windows component. Commands are constant code;
# selected text, paths and grammar arrive as inert JSON over standard input.
_SPEECH_SCRIPT = r'''
$ErrorActionPreference='Stop'
[Console]::InputEncoding=[Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$s=$null; $r=$null; $nameAudio=$null; $nameEvents=$false
try {
 $p=[Console]::In.ReadToEnd() | ConvertFrom-Json
 Add-Type -AssemblyName System.Speech
 $installed=@([System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers())
 $english=@($installed | Where-Object { $_.Id -eq 'MS-2057-80-DESK' -and $_.Culture.Name -eq 'en-GB' })
 if($p.operation -eq 'status') {
  $s=[System.Speech.Synthesis.SpeechSynthesizer]::new()
  $voices=@($s.GetInstalledVoices() | ForEach-Object {
   @{name=$_.VoiceInfo.Name;culture=$_.VoiceInfo.Culture.Name;enabled=$_.Enabled}
  })
  $recognizers=@($installed | ForEach-Object { @{id=$_.Id;name=$_.Name;culture=$_.Culture.Name} })
  $binding=$false; $binding_error=$null
  if($english.Count -gt 0) {
   try { $r=[System.Speech.Recognition.SpeechRecognitionEngine]::new($english[0]); $r.SetInputToDefaultAudioDevice(); $binding=$true }
   catch { $binding_error=$_.Exception.Message }
  }
  @{status='available';voices=$voices;recognizers=$recognizers;offline_desktop_token_ready=($english.Count -eq 1);microphone_binding_ready=$binding;microphone_binding_error=$binding_error;child_pid=$PID} | ConvertTo-Json -Depth 8 -Compress
 } elseif($p.operation -eq 'synthesize') {
  $s=[System.Speech.Synthesis.SpeechSynthesizer]::new()
  $voices=@($s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'en-*' -and $_.VoiceInfo.Id -match '(^|\\)TTS_MS_' })
  if($p.voice) { $voices=@($voices | Where-Object { $_.VoiceInfo.Name -eq $p.voice }) }
  if($voices.Count -eq 0) { throw 'No selected installed English synthesis voice is available' }
  $selected=@($voices | Sort-Object @{Expression={if($_.VoiceInfo.Culture.Name -eq 'en-GB'){0}else{1}}}, @{Expression={$_.VoiceInfo.Name}})[0]
  $s.SelectVoice($selected.VoiceInfo.Name); $s.Rate=-2; $s.Volume=100
  $format=[System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)
  $audio=[IO.MemoryStream]::new()
  try {
   $s.SetOutputToAudioStream($audio,$format); $s.Speak([string]$p.text); $s.SetOutputToNull()
   if($audio.Length -le 0 -or $audio.Length -gt 960000){throw 'Speech reply exceeds the thirty-second PCM output budget'}
   $output=[IO.File]::Open($p.path,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write)
   $writer=[IO.BinaryWriter]::new($output)
   try {
    $writer.Write([Text.Encoding]::ASCII.GetBytes('RIFF')); $writer.Write([int](36+$audio.Length)); $writer.Write([Text.Encoding]::ASCII.GetBytes('WAVEfmt '))
    $writer.Write([int]16); $writer.Write([int16]1); $writer.Write([int16]1); $writer.Write([int]16000); $writer.Write([int]32000); $writer.Write([int16]2); $writer.Write([int16]16)
    $writer.Write([Text.Encoding]::ASCII.GetBytes('data')); $writer.Write([int]$audio.Length); $writer.Write($audio.ToArray()); $writer.Flush()
   } finally {$writer.Dispose()}
  } finally {$audio.Dispose()}
  @{status='synthesized';voice=$selected.VoiceInfo.Name;voice_token=$selected.VoiceInfo.Id;culture=$selected.VoiceInfo.Culture.Name;rate=-2;child_pid=$PID} | ConvertTo-Json -Compress
 } elseif($p.operation -eq 'recognize') {
  if($english.Count -ne 1) { throw 'The installed offline MS-2057-80-DESK acoustic recognizer is unavailable' }
  $selected=$english[0]; $r=[System.Speech.Recognition.SpeechRecognitionEngine]::new($selected)
  $duration=[TimeSpan]::FromSeconds([double]$p.timeout_seconds)
  $r.InitialSilenceTimeout=$duration; $r.BabbleTimeout=$duration
  $document=[System.Speech.Recognition.SrgsGrammar.SrgsDocument]::new()
  $document.Culture=$selected.Culture
  $document.PhoneticAlphabet=[System.Speech.Recognition.SrgsGrammar.SrgsPhoneticAlphabet]::Ipa
  $root=[System.Speech.Recognition.SrgsGrammar.SrgsRule]::new('commands')
  $root.Scope=[System.Speech.Recognition.SrgsGrammar.SrgsRuleScope]::Public
  $pronunciations=@{}
  # Names are lexical compounds in SAPI. Obtain their installed voice's real
  # pronunciation, then let the acoustic engine emit its native token display.
  # Normal command words retain the recognizer's ordinary lexicon.
  function New-NameToken([string]$name) {
   if(-not $pronunciations.ContainsKey($name)) {
    if($null -eq $script:s) {
     $script:s=[System.Speech.Synthesis.SpeechSynthesizer]::new()
     $voices=@($script:s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -eq $selected.Culture.Name -and $_.VoiceInfo.Id -match '(^|\\)TTS_MS_' } | Sort-Object {$_.VoiceInfo.Name})
     if($voices.Count -eq 0){throw 'Installed local voice for name pronunciation is unavailable'}
     $script:s.SelectVoice($voices[0].VoiceInfo.Name)
     $script:nameAudio=[IO.MemoryStream]::new()
     $format=[System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)
     $script:s.SetOutputToAudioStream($script:nameAudio,$format)
     Register-ObjectEvent -InputObject $script:s -EventName PhonemeReached -SourceIdentifier ProjectXNamePhonemes | Out-Null
     $script:nameEvents=$true
    }
    $script:nameAudio.SetLength(0); $script:nameAudio.Position=0
    $script:s.Speak($name)
    $events=@(Get-Event -SourceIdentifier ProjectXNamePhonemes -ErrorAction SilentlyContinue | Sort-Object EventIdentifier)
    if($events.Count -eq 0 -or $events.Count -gt 2048 -or $script:nameAudio.Length -gt 960000){throw 'Name pronunciation exceeds the bounded local lexical budget'}
    $pronunciations[$name]=($events | ForEach-Object {$_.SourceEventArgs.Phoneme}) -join ''
    $events | Remove-Event
   }
   $token=[System.Speech.Recognition.SrgsGrammar.SrgsToken]::new($name)
   $token.Display=$name; $token.Pronunciation=$pronunciations[$name]
   return $token
  }
  $alternatives=[System.Speech.Recognition.SrgsGrammar.SrgsOneOf]::new()
  foreach($pattern in $p.patterns) {
   $builder=[System.Speech.Recognition.SrgsGrammar.SrgsItem]::new()
   foreach($segment in $pattern.segments) {
    $choices=[System.Speech.Recognition.SrgsGrammar.SrgsOneOf]::new()
    foreach($parts in $segment.phrases) {
     $choice=[System.Speech.Recognition.SrgsGrammar.SrgsItem]::new()
     foreach($part in $parts) {
      if($part.name){$choice.Add((New-NameToken ([string]$part.text)))}
      else{$choice.Add([System.Speech.Recognition.SrgsGrammar.SrgsText]::new([string]$part.text))}
     }
     $choices.Add($choice)
    }
    $piece=[System.Speech.Recognition.SrgsGrammar.SrgsItem]::new()
    if($segment.optional){$piece.SetRepeat(0,1)}
    $piece.Add($choices); $builder.Add($piece)
   }
   $alternatives.Add($builder)
  }
  $root.Add($alternatives); $document.Rules.Add($root); $document.Root=$root
  $commandGrammar=[System.Speech.Recognition.Grammar]::new($document)
  $commandGrammar.Name='ProjectX.Commands'; $commandGrammar.Priority=127; $commandGrammar.Weight=1.0
  $r.LoadGrammar($commandGrammar)
  $dictation=[System.Speech.Recognition.DictationGrammar]::new()
  $dictation.Name='ProjectX.Dictation'; $dictation.Weight=0.2
  $r.LoadGrammar($dictation)
  if($p.path) { $r.SetInputToWaveFile([string]$p.path) } else { $r.SetInputToDefaultAudioDevice() }
  $answer=$r.Recognize($duration)
  if($null -eq $answer) { @{status='no_match';text='';confidence=0;recognizer=$selected.Id;culture=$selected.Culture.Name;child_pid=$PID} | ConvertTo-Json -Compress }
  else { @{status='recognized';text=$answer.Text;confidence=$answer.Confidence;recognizer=$selected.Id;culture=$selected.Culture.Name;recognition_grammar=$answer.Grammar.Name;words=@($answer.Words | ForEach-Object { @{text=$_.Text;confidence=$_.Confidence;lexical_form=$_.LexicalForm;pronunciation=$_.Pronunciation} });native_name_pronunciation_count=$pronunciations.Count;child_pid=$PID} | ConvertTo-Json -Depth 8 -Compress }
 } else { throw 'Unknown local speech operation' }
} catch { @{status='unavailable';error=$_.Exception.Message} | ConvertTo-Json -Compress }
finally { if($nameEvents){Unregister-Event -SourceIdentifier ProjectXNamePhonemes -ErrorAction SilentlyContinue; Get-Event -SourceIdentifier ProjectXNamePhonemes -ErrorAction SilentlyContinue | Remove-Event}; if($null -ne $r){$r.Dispose()}; if($null -ne $s){$s.Dispose()}; if($null -ne $nameAudio){$nameAudio.Dispose()} }
'''


def _speech_call(payload, timeout_seconds=15):
    result = {'provider': 'Windows.System.Speech', 'offline': True,
              'child_audit': {'kind': 'constant_local_System.Speech_script',
                  'script_sha256': hashlib.sha256(_SPEECH_SCRIPT.encode('utf-8')).hexdigest(),
                  'required_recognizer_token': _SPEECH_RECOGNIZER_ID,
                  'authored_external_calls': 0, 'native_egress_enforced': False,
                  'native_external_calls_observed': None}}
    if os.name != 'nt':
        return dict(result, status='unavailable', error='Windows System.Speech requires Windows')
    executable = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
    encoded = base64.b64encode(_SPEECH_SCRIPT.encode('utf-16le')).decode('ascii')
    try:
        command = [str(executable), '-NoLogo', '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded]
        with _approved_network_child(command, kind='local_sapi', native=True):
            completed = subprocess.run(command, input=json.dumps(payload, ensure_ascii=True), text=True, encoding='utf-8',
                                       capture_output=True, timeout=timeout_seconds, creationflags=subprocess.CREATE_NO_WINDOW,
                                       env=_network_child_environment())
        result['native_exit_code'] = completed.returncode
        if completed.returncode != 0:
            return dict(result, status='unavailable', error='Windows speech host failed')
        data = json.loads(completed.stdout.strip().lstrip('\ufeff'))
        if not isinstance(data, dict): raise ValueError('invalid Windows speech response')
        result.update(data)
        result['child_audit']['child_pid'] = data.get('child_pid')
        result['child_audit']['actual_recognizer_token'] = data.get('recognizer')
        if payload.get('operation') == 'recognize' and data.get('status') == 'recognized' and data.get('recognizer') != _SPEECH_RECOGNIZER_ID:
            result.update(status='unavailable', text='', confidence=0.0, error='unexpected local speech token')
    except subprocess.TimeoutExpired:
        result.update(status='timeout', error='bounded Windows speech operation timed out')
    except (OSError, ValueError):
        result.update(status='unavailable', error='Windows speech host unavailable or returned invalid metadata')
    if 'error' in result: result['error'] = str(result['error'])[:500]
    return result


def _audio_devices(*, capture):
    """Enumerate active Windows wave input/output endpoints without playback/capture."""
    if os.name != 'nt': return []
    import ctypes
    from ctypes import wintypes
    class Caps(ctypes.Structure):
        _fields_ = [('manufacturer', wintypes.WORD), ('product', wintypes.WORD), ('version', wintypes.DWORD),
                    ('name', wintypes.WCHAR * 32), ('formats', wintypes.DWORD), ('channels', wintypes.WORD),
                    ('reserved', wintypes.WORD)]
        if not capture: _fields_.append(('support', wintypes.DWORD))
    api = ctypes.WinDLL('winmm')
    count = api.waveInGetNumDevs if capture else api.waveOutGetNumDevs
    query = api.waveInGetDevCapsW if capture else api.waveOutGetDevCapsW
    count.restype = wintypes.UINT
    query.argtypes = [ctypes.c_size_t, ctypes.POINTER(Caps), wintypes.UINT]
    result = []
    for index in range(min(count(), 64)):
        caps = Caps()
        if query(index, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
            result.append({'id': index, 'name': caps.name, 'channels': caps.channels, 'formats': caps.formats,
                           'enabled': True, 'default': None})
    return result


def speech_status():
    """Report installed local facilities; bind and dispose, never recognize audio."""
    result = _speech_call({'operation': 'status'}, timeout_seconds=10)
    result['microphones'] = _audio_devices(capture=True)
    result['speakers'] = _audio_devices(capture=False)
    result['ptt_ready'] = bool(result.get('microphone_binding_ready') and result['microphones'])
    result['playback_ready'] = bool(result['speakers'])
    result['default_audio_selection'] = 'Windows default audio device mapper'
    result['default_endpoint_id_known'] = False
    result['microphone_recording_started'] = False
    return result


def _wav_metadata(path):
    info = _stat(path)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 2 * 1024 * 1024:
        raise ValueError('speech requires a bounded ordinary PCM WAV file')
    with wave.open(str(path), 'rb') as stream:
        rate, channels, width, frames = stream.getframerate(), stream.getnchannels(), stream.getsampwidth(), stream.getnframes()
        if (stream.getcomptype() != 'NONE' or channels != 1 or width != 2 or rate not in {8000, 16000, 22050, 44100, 48000}
                or frames <= 0 or frames > rate * 30):
            raise ValueError('speech requires 1..30 seconds of mono 16-bit PCM WAV audio')
        if len(stream.readframes(frames)) != frames * channels * width:
            raise ValueError('speech WAV samples are truncated')
    return {'sample_rate': rate, 'channels': channels, 'sample_width': width, 'frames': frames,
            'duration_seconds': frames / rate, 'sha256': _hash_file(path)[0]}


def speech_synthesize(text, output_wav, *, voice=None):
    """Synthesize actual local PCM samples to a new owner-selected WAV file."""
    if (not isinstance(text, str) or not text.strip() or len(text) > 4096 or '\x00' in text
            or voice is not None and (not isinstance(voice, str) or not voice or len(voice) > 128)):
        raise ValueError('bounded speech text and installed voice name required')
    path = checked_path(output_wav)
    checked_path(path.parent, directory=True, must_exist=True)
    if path.suffix.casefold() != '.wav' or path.exists():
        raise ValueError('speech output must be a new WAV file')
    temporary = path.with_name(path.stem + '.speech-pending.wav')
    if temporary.exists(): raise ValueError('speech staging collision')
    _speech_output_capacity(path)
    result = _speech_call({'operation': 'synthesize', 'text': text, 'path': str(temporary), 'voice': voice}, 30)
    try:
        if result.get('status') == 'synthesized':
            result.update(_wav_metadata(temporary))
            if path.exists(): raise ValueError('speech output changed during synthesis')
            os.replace(temporary, path)
            result['path'] = str(path)
    finally:
        if temporary.exists():
            checked_path(temporary, must_exist=True).unlink()
    return result


def _speech_output_capacity(path):
    """Preflight generated brain audio against its physical memory category."""
    for root in path.parents:
        # Presence locates the owner brain; key contents are never accessed.
        if not (root / '.brain-key').exists(): continue
        recovery = root / 'recovery'
        if path.is_relative_to(recovery): raise PermissionError('speech output cannot occupy authenticated recovery storage')
        # The temporary is replaced by the requested new output; they never
        # coexist. The PCM length bound is enforced before any file is written.
        _brain_category_capacity(root, extra_files=1, extra_bytes=960044)
        return


def _brain_category_capacity(root, *, extra_files, extra_bytes):
    """Physical metadata-only preflight; exclude only the separate recovery tree."""
    recovery = root / 'recovery'
    count = total = 0; pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                child = Path(entry.path)
                if child == recovery: continue
                info = _stat(child)
                if stat.S_ISDIR(info.st_mode): pending.append(child)
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    count += 1; total += info.st_size
                else: raise PermissionError('brain memory category requires ordinary entries')
                if count + extra_files > 60 or total + extra_bytes >= 32 * 1024 ** 2:
                    raise ValueError('brain memory file or byte ceiling exceeded before creation')
    check_projectx_capacity(root, extra_files=extra_files, extra_bytes=extra_bytes)


@functools.lru_cache(maxsize=1)
def _capacity_native_api():
    """Cache immutable Windows API/type definitions, never observed metadata."""
    if os.name != 'nt': return None
    import ctypes as c
    try:
        query = c.WinDLL('ntdll').NtQueryInformationByName
    except (AttributeError, OSError):
        return None
    class FileBasic(c.Structure):
        _fields_ = [(name, c.c_int64) for name in ('FileId', 'CreationTime', 'LastAccessTime',
            'LastWriteTime', 'ChangeTime', 'AllocationSize', 'EndOfFile')]
        _fields_ += [(name, c.c_uint32) for name in ('FileAttributes', 'ReparseTag',
            'NumberOfLinks', 'DeviceType', 'DeviceCharacteristics', 'Reserved')]
        _fields_ += [('VolumeSerialNumber', c.c_uint64), ('FileId128', c.c_ubyte * 16)]
    class Unicode(c.Structure):
        _fields_ = [('Length', c.c_ushort), ('MaximumLength', c.c_ushort), ('Buffer', c.c_wchar_p)]
    class Attributes(c.Structure):
        _fields_ = [('Length', c.c_uint32), ('RootDirectory', c.c_void_p),
            ('ObjectName', c.POINTER(Unicode)), ('Attributes', c.c_uint32),
            ('SecurityDescriptor', c.c_void_p), ('SecurityQualityOfService', c.c_void_p)]
    class Status(c.Structure):
        _fields_ = [('Status', c.c_void_p), ('Information', c.c_size_t)]
    if c.sizeof(FileBasic) != 104 or FileBasic.NumberOfLinks.offset != 64:
        return None
    query.argtypes = [c.POINTER(Attributes), c.POINTER(Status), c.c_void_p, c.c_uint32, c.c_int]
    query.restype = c.c_int32
    return c, query, FileBasic, Unicode, Attributes, Status


def _capacity_metadata_query():
    """One scan's fresh by-name observations, with exact fresh lstat fallback.

    FileStatBasicInformation supplies real link counts without a file handle.
    All buffers belong to this scan. OBJ_DONT_REPARSE rejects alias traversal;
    unsupported hosts, paths, devices and query failures retain lstat semantics.
    """
    def fallback(path):
        info = os.lstat(path)
        return (stat.S_ISDIR(info.st_mode), stat.S_ISREG(info.st_mode),
            bool(stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0)
                 & stat.FILE_ATTRIBUTE_REPARSE_POINT), info.st_nlink, info.st_size)
    api = _capacity_native_api()
    if api is None: return fallback
    c, query, FileBasic, Unicode, Attributes, Status = api
    info, name, status = FileBasic(), Unicode(), Status()
    attributes = Attributes(c.sizeof(Attributes), None, c.pointer(name), 0x1040, None, None)
    pa, ps, pi = c.byref(attributes), c.byref(status), c.byref(info)
    def fresh(path):
        # The repository uses local absolute DOS paths. Never invent authority
        # for UNC, relative, device or extended names during NT conversion.
        if not (len(path) >= 3 and path[0].isascii() and path[0].isalpha()
                and path[1] == ':' and path[2] in ('\\', '/')):
            return fallback(path)
        native = '\\??\\' + path.replace('/', '\\')
        length = (2 * len(native) if native.isascii() else
                  len(native.encode('utf-16-le', errors='surrogatepass')))
        if length > 65532: return fallback(path)
        name.Buffer = native; name.Length = length; name.MaximumLength = length + 2
        result = query(pa, ps, pi, 104, 77)
        if result & 0xffffffff == 0xc000050b:
            raise PermissionError(f'links/reparse points are forbidden: {path}')
        if result != 0 or info.DeviceType != 7 or info.EndOfFile < 0 or info.NumberOfLinks < 1:
            return fallback(path)
        if info.FileAttributes & 0x40: return fallback(path)
        directory = bool(info.FileAttributes & 0x10)
        return (directory, not directory, bool(info.FileAttributes & 0x400 or info.ReparseTag),
                info.NumberOfLinks, info.EndOfFile)
    return fresh


def check_projectx_capacity(brain_root, *, extra_files=0, extra_bytes=0):
    """Guard the actual ProjectX physical tree; scratch is never excluded here."""
    target = checked_path(brain_root, directory=True, must_exist=False)
    project = None
    for ancestor in (target, *target.parents):
        try:
            marker = _stat(ancestor / 'AGENTS.md')
            engine = _stat(ancestor / 'XAIP_CORE')
        except FileNotFoundError:
            continue
        if stat.S_ISREG(marker.st_mode) and marker.st_nlink == 1 and stat.S_ISDIR(engine.st_mode):
            project = ancestor
            break
    if project is None: return None
    if type(extra_files) is not int or extra_files < 0 or type(extra_bytes) is not int or extra_bytes < 0:
        raise ValueError('physical capacity reservations must be nonnegative integers')
    if extra_files > 650 or extra_bytes >= 140 * 1024 ** 2:
        raise ValueError('whole physical ProjectX file or byte ceiling exceeded before write')
    count = total = 0; pending = [project]
    metadata = _capacity_metadata_query()
    while pending:
        directory = pending.pop()
        at_project_root = directory == project
        with os.scandir(directory) as entries:
            for entry in entries:
                ordinary_directory, ordinary_file, reparse, links, size = metadata(entry.path)
                if reparse:
                    raise PermissionError(f'links/reparse points are forbidden: {entry.path}')
                if not (ordinary_directory or ordinary_file):
                    raise PermissionError(f'special files are forbidden: {entry.path}')
                if ordinary_file and links != 1:
                    raise PermissionError(f'hardlinked files are forbidden: {entry.path}')
                if (at_project_root and os.path.normcase(entry.name) == os.path.normcase('.git')
                        and ordinary_directory): continue
                if ordinary_directory: pending.append(entry.path)
                elif ordinary_file and links == 1:
                    count += 1; total += size
                else: raise PermissionError('physical ProjectX guard requires ordinary entries')
                if count + extra_files > 650 or total + extra_bytes >= 140 * 1024 ** 2:
                    raise ValueError('whole physical ProjectX file or byte ceiling exceeded before write')
    return {'files': count, 'bytes': total, 'peak_files': count + extra_files, 'peak_bytes': total + extra_bytes}


def _owning_brain(target):
    for ancestor in (target, *target.parents):
        if (ancestor / '.brain-key').exists():
            return checked_path(ancestor, directory=True, must_exist=True)
    return None


def _brain_effect_preflight(target, actions, *, audit_bytes=0, audit_files=0,
                            recovery_files=0, recovery_bytes=0, evidence_bytes=0):
    """Reserve owner effects, native audits and the later signed persistence peak."""
    brain = _owning_brain(target)
    new_paths = set(); owner_bytes = 0; atomic = False
    for action in actions:
        if action['kind'] not in {'move', 'copy', 'generate', 'replace', 'restore'}: continue
        name = action.get('destination') or action.get('source')
        if not name: continue
        path = target / name
        if not path.exists(): new_paths.add(str(path))
        owner_bytes += action.get('after_size', action.get('size', 0))
        atomic = atomic or action['kind'] in {'copy', 'generate', 'replace', 'restore'}
    if brain is None:
        check_projectx_capacity(target,
            extra_files=len(new_paths) + audit_files + int(atomic or audit_files > 0) + recovery_files,
            extra_bytes=owner_bytes + audit_bytes + recovery_bytes)
        return
    observed = inventory_category(brain)
    metadata_bytes = sum(observed['lengths'].get(name, 0) for name in ('brain.json', 'BRAIN_STATUS.md', 'inbox_state.json'))
    # Checkpoint staging or pending bundle + atomic metadata replacement reaches
    # two extra files. Retain old metadata bytes throughout the replacement peak.
    persistence_reserve = 4 * metadata_bytes + 8 * evidence_bytes + 65536
    added_files = len(new_paths) + audit_files + int(atomic or audit_files > 0) + 2
    added_bytes = owner_bytes + audit_bytes + persistence_reserve
    _brain_category_capacity(brain, extra_files=added_files, extra_bytes=added_bytes)
    check_projectx_capacity(brain, extra_files=added_files + recovery_files,
                            extra_bytes=added_bytes + recovery_bytes)


def inventory_category(brain_root):
    """Observe physical memory/recovery metadata, including legitimate Archive folders."""
    root = checked_path(brain_root, directory=True, must_exist=True)
    identity = _identity(_stat(root))
    categories = {name: {'files': 0, 'bytes': 0, 'lengths': {}, 'directories': []} for name in ('memory', 'recovery')}
    pending = [(root, 0)]; entries_seen = 0
    while pending:
        directory, depth = pending.pop()
        if depth > 32: raise ValueError('brain inventory depth bound exceeded')
        with os.scandir(directory) as entries:
            for entry in entries:
                entries_seen += 1
                if entries_seen > 4096: raise ValueError('brain inventory entry bound exceeded')
                path = Path(entry.path); info = _stat(path)
                relative = path.relative_to(root).as_posix()
                category = categories['recovery' if relative == 'recovery' or relative.startswith('recovery/') else 'memory']
                if stat.S_ISDIR(info.st_mode):
                    category['directories'].append(relative); pending.append((path, depth + 1))
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    category['files'] += 1; category['bytes'] += info.st_size; category['lengths'][relative] = info.st_size
                else: raise PermissionError('brain inventory requires ordinary entries')
    if _identity(_stat(root)) != identity: raise ValueError('brain root replaced during inventory')
    result = categories['memory']
    result.update(root=str(root), root_identity=identity, recovery=categories['recovery'])
    return result


def _speech_patterns(root_dir, active_phrases, grammar):
    """Build authored command choices from selected names and active local lessons."""
    def words(values):
        result = []; seen = set()
        for value in values:
            if not isinstance(value, str) or '\x00' in value or len(value) > 256:
                raise ValueError('speech vocabulary requires bounded inert strings')
            value = ' '.join(value.replace('"', '').strip().rstrip('.!?;').split())
            if value and value.casefold() not in seen:
                result.append(value); seen.add(value.casefold())
                if len(result) > 1024: raise ValueError('speech vocabulary choice budget exceeded')
        return result
    selectors = ['text files', 'txt files', 'dot txt files', 'markdown files', 'CSV files',
                 'Python files', 'backup files', 'all files', 'files', 'the selected files',
                 'this file', 'that file', 'the document', 'the reports']
    targets = ['Archive', 'Saved', 'Notes', 'Documents', 'Reports', 'this folder', 'the selected folder']
    constraints = ['preserve backups', 'while preserving backups', 'leave backups untouched',
                   'without changing backups', 'and preserve backups', 'except Python files',
                   'without changing Python files', 'in this folder', 'in the selected folder']
    if not isinstance(active_phrases, (list, tuple)) or len(active_phrases) > 128:
        raise ValueError('at most 128 active local speech phrases are supported')
    aliases = {'selector': [], 'destination': [], 'constraint': []}
    for phrase in active_phrases:
        if not isinstance(phrase, dict) or phrase.get('kind') not in aliases: continue
        kind = phrase['kind']
        aliases[kind].extend(words([phrase.get('alias')]))
        if kind == 'destination':
            aliases[kind].extend(words([phrase.get('value'), phrase.get('canonical')]))
        elif isinstance(phrase.get('canonical'), str):
            aliases[kind].extend(words([phrase['canonical']]))
        if kind == 'constraint':
            aliases[kind].extend(words([prefix + phrase['alias'] for prefix in ('and ', 'with ', 'while ')]))
    selectors = aliases['selector'] + selectors
    targets = aliases['destination'] + targets
    constraints = aliases['constraint'] + constraints
    names = []
    if root_dir is not None:
        observed = companion_metadata(root_dir, max_files=128, max_bytes=16 * 1024 * 1024, with_fingerprint=False)
        selectors.extend(name for name in observed['files'] if len(name) <= 256)
        targets.extend(name for name in observed['directories'] if len(name) <= 256)
        names.extend(observed['files']); names.extend(observed['directories'])
    selectors, targets = words(selectors), words(targets)
    names.extend(aliases['selector']); names.extend(aliases['destination'])
    # Explicit phrases use the same native lexical route as selected local names.
    # Only lexical compounds need a native pronunciation; ordinary words remain
    # recognizer words. Longest selected names also preserve embedded spaces.
    compounds = {name.casefold(): name for name in words(names)
                 if re.search(r'[^\w\s]|_|[a-z][A-Z]', name)}
    def token_parts(value):
        candidates = dict(compounds)
        for token in value.split():
            if re.search(r'[^\w]|_|[a-z][A-Z]', token): candidates.setdefault(token.casefold(), token)
        if not candidates: return [{'text': value, 'name': False}]
        expression = re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(name) for name in
            sorted(candidates, key=lambda name: (-len(name), name))) + r')(?!\w)', re.IGNORECASE)
        result = []; offset = 0
        for match in expression.finditer(value):
            if value[offset:match.start()].strip(): result.append({'text': value[offset:match.start()].strip(), 'name': False})
            result.append({'text': match.group(), 'name': True}); offset = match.end()
        if value[offset:].strip(): result.append({'text': value[offset:].strip(), 'name': False})
        return result
    def piece(values, optional=False):
        choices = words(values)
        return {'choices': choices, 'phrases': [token_parts(value) for value in choices], 'optional': optional}
    determiner = piece(['the', 'all', 'my', 'selected'], True)
    constraint = piece(constraints, True)
    patterns = [
        {'segments': [piece(['Status', 'Help', 'Pause', 'Resume', 'Stop', 'Undo', 'Project X is ready'])]},
        {'segments': [piece(['please'], True), piece(['list', 'show', 'find', 'count', 'inspect', 'read']),
                      determiner, piece(selectors), constraint]},
        {'segments': [piece(['please'], True), piece(['move', 'copy', 'archive', 'quarantine', 'organize']),
                      determiner, piece(selectors), piece(['into', 'to', 'in']), piece(targets), constraint]},
        {'segments': [piece(['please'], True), piece(['archive', 'organize', 'quarantine']),
                      determiner, piece(selectors), constraint]},
    ]
    for phrase in active_phrases:
        if isinstance(phrase, str):
            choices = words([phrase])
            if choices: patterns.append({'segments': [piece(choices)]})
            continue
        if not isinstance(phrase, dict): raise ValueError('active speech phrase must be text or validated lesson content')
        if phrase.get('kind') in aliases: continue
        parts, slots = phrase.get('example_parts'), phrase.get('slots')
        if not isinstance(parts, list) or not 1 <= len(parts) <= 33 or not isinstance(slots, list) or len(slots) > 16:
            raise ValueError('bounded speech lesson parts and slots required')
        segments = []
        for part in parts:
            if isinstance(part, str):
                literal = words([part])
                if literal: segments.append(piece(literal))
            elif isinstance(part, dict) and type(part.get('slot')) is int and 0 <= part['slot'] < len(slots):
                slot = slots[part['slot']]
                if not isinstance(slot, dict) or not isinstance(slot.get('value'), str):
                    raise ValueError('bounded inert speech slot value required')
                values = [slot['value']]
                values.extend(['one', 'two', 'three', 'four', 'five', 'ten'] if slot.get('kind') == 'number'
                              else selectors + targets)
                segments.append(piece(values))
            else: raise ValueError('invalid speech lesson segment')
        if segments: patterns.append({'segments': segments})
    if grammar is not None: patterns.append({'segments': [piece(grammar)]})
    if len(_canonical(patterns)) > 512 * 1024: raise ValueError('speech grammar byte budget exceeded')
    return patterns


def speech_recognize(input_wav=None, *, timeout_seconds=5, grammar=None, push_to_talk=False,
                     root_dir=None, active_phrases=()):
    """Recognize real WAV samples or explicitly requested, bounded live audio.

    Grammar is the supported command vocabulary, never a supplied transcript.
    Recognized speech remains untrusted input to the shared authorization loop.
    """
    if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds) or not 0.1 <= timeout_seconds <= 30
            or type(push_to_talk) is not bool):
        raise ValueError('speech timeout must be finite and between 0.1 and 30 seconds')
    if grammar is not None and (not isinstance(grammar, (list, tuple)) or not 2 <= len(grammar) <= 128
            or not all(isinstance(item, str) and item.strip() and len(item) <= 256 and '\x00' not in item for item in grammar)
            or len(set(item.casefold() for item in grammar)) != len(grammar)):
        raise ValueError('speech grammar requires 2..128 distinct supported command phrases')
    if input_wav is None and not push_to_talk:
        raise PermissionError('live microphone recognition requires explicit push-to-talk')
    if input_wav is not None and push_to_talk:
        raise ValueError('select either WAV acoustic input or live push-to-talk')
    path = checked_path(input_wav, must_exist=True) if input_wav is not None else None
    metadata = _wav_metadata(path) if path is not None else None
    patterns = _speech_patterns(root_dir, active_phrases, grammar)
    result = _speech_call({'operation': 'recognize', 'path': str(path) if path is not None else None,
                          'timeout_seconds': timeout_seconds, 'patterns': patterns},
                         timeout_seconds + 10)
    result['input_kind'] = 'wav_acoustic' if path is not None else 'live_push_to_talk'
    result['push_to_talk'] = push_to_talk
    result['grammar_policy'] = 'priority_structured_commands_and_active_lessons_plus_dictation'
    result['command_pattern_count'] = len(patterns)
    if path is not None:
        if _wav_metadata(path) != metadata: raise ValueError('speech WAV changed during recognition')
        result['audio_sha256'] = metadata['sha256']
    result.setdefault('text', '')
    result.setdefault('confidence', 0.0)
    return result


def speech_play(input_wav):
    """Play one validated local WAV only when the caller requests spoken output."""
    path = checked_path(input_wav, must_exist=True)
    metadata = _wav_metadata(path)
    if os.name != 'nt': return {'status': 'unavailable', 'error': 'Windows audio playback requires Windows'}
    # A separate bounded process prevents an unresponsive audio device from
    # blocking the companion indefinitely. Text/path never becomes Python code.
    code = ('import sys; sys.path.insert(0,sys.argv[2]); '
            'from xaip import computer_tools; computer_tools.install_network_guard_from_environment(); '
            'import winsound; '
            'winsound.PlaySound(sys.argv[1],winsound.SND_FILENAME|winsound.SND_NODEFAULT|winsound.SND_SYNC)')
    try:
        command = [sys.executable, '-B', '-c', code, str(path), str(Path(__file__).resolve().parents[2])]
        with _approved_network_child(command, kind='python_runtime'):
            completed = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=metadata['duration_seconds'] + 5, creationflags=subprocess.CREATE_NO_WINDOW,
                env=_network_child_environment())
        status = 'played' if completed.returncode == 0 else 'unavailable'
    except subprocess.TimeoutExpired:
        status = 'timeout'
    except OSError:
        status = 'unavailable'
    if _wav_metadata(path) != metadata: raise ValueError('speech WAV changed during playback')
    return dict(metadata, status=status, path=str(path), provider='Windows.winsound', offline=True)


def process_sample(pid=None):
    """Read cumulative CPU and working set for one process, with its creation pin."""
    selected = os.getpid() if pid is None else pid
    if type(selected) is not int or selected <= 0: raise ValueError('positive process id required')
    result = {'pid': selected, 'monotonic_seconds': time.perf_counter(), 'alive': False}
    if os.name != 'nt':
        return dict(result, status='unavailable', error='Windows process counters require Windows')
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
              'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage')]
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]; kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    handle = kernel.OpenProcess(0x0400 | 0x0010, False, selected)
    if not handle: return dict(result, status='unavailable', error='process not accessible')
    try:
        creation, end, user, system = (wintypes.FILETIME() for _ in range(4))
        if not kernel.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(end), ctypes.byref(system), ctypes.byref(user)):
            raise OSError('process CPU counters unavailable')
        value = lambda item: (item.dwHighDateTime << 32) | item.dwLowDateTime
        if value(end):
            return dict(result, status='exited', alive=False, creation_time_100ns=value(creation),
                        process_cpu_seconds=(value(user) + value(system)) / 10_000_000)
        counters = Counters(); counters.cb = ctypes.sizeof(counters)
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            raise OSError('process working set unavailable')
        result.update(status='sampled', alive=value(end) == 0, creation_time_100ns=value(creation),
                      process_cpu_seconds=(value(user) + value(system)) / 10_000_000,
                      working_set_bytes=counters.WorkingSetSize, private_bytes=counters.PrivateUsage,
                      monotonic_seconds=time.perf_counter())
    except OSError as error:
        result.update(status='unavailable', error=str(error))
    finally:
        kernel.CloseHandle(handle)
    return result


def companion_metadata(root, *, max_files=256, max_bytes=16 * 1024 * 1024, with_fingerprint=True):
    """Five-second bounded reconciliation hint; filenames and metadata, no contents."""
    if (type(max_files) is not int or not 1 <= max_files <= 10000
            or type(max_bytes) is not int or not 1 <= max_bytes <= 1024 ** 3 or type(with_fingerprint) is not bool):
        raise ValueError('bounded companion metadata budget required')
    path = checked_path(root, directory=True, must_exist=True)
    identity = _identity(_stat(path)); started = time.perf_counter()
    files = {}; directories = []; used = 0; truncated = False; pending = [path]
    while pending and not truncated:
        current = pending.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                if time.perf_counter() - started >= 5 or len(files) + len(directories) >= max_files:
                    truncated = True; break
                if entry.name.casefold() in _KEY_NAMES or entry.name.casefold() == '.git': continue
                child = current / entry.name
                info = _stat(child)
                relative = child.relative_to(path).as_posix()
                if stat.S_ISDIR(info.st_mode):
                    directories.append(relative); pending.append(child)
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    if used + info.st_size > max_bytes: truncated = True; break
                    used += info.st_size
                    files[relative] = {'size': info.st_size, 'mtime_ns': info.st_mtime_ns,
                                       'identity': _identity(info)}
                else: raise PermissionError('companion metadata requires ordinary files and directories')
    if _identity(_stat(path)) != identity: raise ValueError('companion root replaced during metadata observation')
    result = {'root': str(path), 'root_identity': identity, 'files': dict(sorted(files.items())),
              'directories': sorted(directories), 'truncated': truncated, 'observed_bytes': used}
    if with_fingerprint: result['fingerprint'] = _digest(result)
    return result


def companion_file_stamp(root, relative):
    """Observe one ordinary file's identity and size, never its contents."""
    brain = checked_path(root, directory=True, must_exist=True)
    root_identity = _identity(_stat(brain))
    # The private key is a stat-only special case; no general key path facade.
    path = brain / '.brain-key' if relative == '.brain-key' else _path(brain, relative, directory=False)
    try:
        info = _stat(path)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise PermissionError('companion stamp requires an ordinary unlinked file')
    if _identity(_stat(brain)) != root_identity: raise ValueError('companion stamp root changed')
    return {'mtime_ns': info.st_mtime_ns, 'size': info.st_size, 'volume': info.st_dev, 'inode': info.st_ino}


_COMPANION_PROCESSES = {}


def spawn_companion_process(brain_dir):
    """Start only the installed local companion entry point, hidden on Windows."""
    if os.name != 'nt': raise OSError('resident companion requires Windows')
    brain = checked_path(brain_dir, directory=True, must_exist=True)
    for pid, process in tuple(_COMPANION_PROCESSES.items()):
        if process.poll() is not None: del _COMPANION_PROCESSES[pid]
    if len(_COMPANION_PROCESSES) >= 8: raise RuntimeError('companion process handle budget exhausted')
    environment = _network_child_environment()
    code = ('import sys; sys.path.insert(0,sys.argv[2]); '
            'from xaip import computer_tools; computer_tools.install_network_guard_from_environment(); '
            'from xaip.cognition.autopilot import run_companion_process; run_companion_process(sys.argv[1])')
    command = [sys.executable, '-B', '-c', code, str(brain), str(Path(__file__).resolve().parents[2])]
    with _approved_network_child(command, kind='python_runtime'):
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   env=environment, creationflags=subprocess.CREATE_NO_WINDOW, close_fds=True)
    _COMPANION_PROCESSES[process.pid] = process
    return dict(process_sample(process.pid), status='started', brain_dir=str(brain))


_WRITER_LOCKS = {}
_WRITER_MUTEX = threading.Lock()
_WRITER_LOCAL = threading.local()
# Windows byte locks deny reads as well as competing locks. Keep coordination
# outside the bounded one-byte sentinel and ordinary buffered/EOF read ranges;
# seeking and locking beyond EOF never extends the sentinel on disk.
_WRITER_COORDINATION_OFFSET = 0x7FFFFFFF


@contextmanager
def _writer_creation_gate(name, *, timeout_seconds):
    """Serialize the capacity-check/create window across cooperating processes."""
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateMutexW(None, False, 'Local\\ProjectX-WriterCreate-' + hashlib.sha256(name.encode('utf-8')).hexdigest())
    if not handle: raise OSError('brain writer creation mutex unavailable')
    acquired = False
    try:
        status = kernel.WaitForSingleObject(handle, max(0, math.ceil(timeout_seconds * 1000)))
        if status == 258: raise TimeoutError('brain writer creation is busy')
        if status not in (0, 128): raise OSError('brain writer creation mutex failed')
        acquired = True
        yield
    finally:
        if acquired: kernel.ReleaseMutex(handle)
        kernel.CloseHandle(handle)


@contextmanager
def brain_writer_lock(brain_dir, *, timeout_seconds=2):
    """Reentrant same-thread lock; serialize threads/processes on one pinned file."""
    if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds) or not 0 <= timeout_seconds <= 30):
        raise ValueError('writer lock requires a bounded finite timeout')
    if os.name != 'nt': raise OSError('brain writer lock requires Windows')
    import msvcrt
    brain = checked_path(brain_dir, directory=True, must_exist=True)
    path = checked_path(brain / '.companion-writer.lock')
    name = str(brain).casefold()
    deadline = time.perf_counter() + timeout_seconds
    with _WRITER_MUTEX:
        local_lock = _WRITER_LOCKS.setdefault(name, threading.RLock())
    if not local_lock.acquire(timeout=timeout_seconds): raise TimeoutError('brain writer thread is busy')
    active = getattr(_WRITER_LOCAL, 'active', None)
    if active is None: active = _WRITER_LOCAL.active = {}
    try:
        if name in active:
            nested_info = _stat(path)
            if active[name] != _identity(nested_info) or nested_info.st_size != 1:
                raise PermissionError('nested companion lock file replaced or changed')
            yield {'path': str(path), 'pid': os.getpid()}
            return
        acquired = False
        with _writer_creation_gate(name, timeout_seconds=max(0, deadline - time.perf_counter())):
            if not path.exists(): _brain_category_capacity(brain, extra_files=1, extra_bytes=1)
            stream = path.open('a+b')
        with stream:
            while not acquired:
                stream.seek(_WRITER_COORDINATION_OFFSET)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    acquired = True
                except OSError:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0: raise TimeoutError('brain writer is busy')
                    time.sleep(min(0.02, remaining))
            try:
                pin = _identity(os.fstat(stream.fileno()))
                if pin != _identity(_stat(path)): raise PermissionError('companion writer lock file replaced')
                if os.fstat(stream.fileno()).st_size == 0:
                    _brain_category_capacity(brain, extra_files=0, extra_bytes=1)
                    stream.write(b'\x00'); stream.flush(); os.fsync(stream.fileno())
                if checked_path(path, must_exist=True).stat().st_size != 1:
                    raise PermissionError('companion writer lock changed')
                active[name] = pin
                yield {'path': str(path), 'pid': os.getpid()}
            finally:
                active.pop(name, None)
                stream.seek(_WRITER_COORDINATION_OFFSET)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    finally:
        local_lock.release()


_NETWORK_ENV = 'PROJECTX_NETWORK_GUARD'
_NETWORK_SCHEMA = 'projectx-process-network-guard-v1'
_NETWORK_ACTIVE = {}
_NETWORK_MUTEX = threading.RLock()
_NETWORK_LOCAL = threading.local()
_NETWORK_HOOK_INSTALLED = False
_NETWORK_PATCHES = []
_NETWORK_AUDIT_LIMIT = 256 * 1024


def _network_loopback(host):
    if isinstance(host, bytes):
        try: host = host.decode('ascii')
        except UnicodeError: return False
    if not isinstance(host, str): return False
    if host.casefold().rstrip('.') == 'localhost': return True
    try:
        address = ipaddress.ip_address(host)
        return address.is_loopback or bool(getattr(address, 'ipv4_mapped', None)
                                           and address.ipv4_mapped.is_loopback)
    except ValueError:
        return False


def _network_log(context, record):
    records = context['records']
    if len(records) >= 512:
        context['overflow'] = True
        raise PermissionError('process network audit record budget exceeded')
    records.append(record)
    path = context.get('audit_path')
    if path is None: return
    encoded = _canonical(record) + b'\n'
    with _writer_creation_gate(str(path).casefold(), timeout_seconds=2):
        if path.exists():
            info = _stat(path)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise PermissionError('network audit requires an ordinary file')
            length = info.st_size
        else: length = 0
        if length + len(encoded) > _NETWORK_AUDIT_LIMIT:
            context['overflow'] = True
            raise PermissionError('process network audit byte budget exceeded')
        with path.open('ab') as stream:
            stream.write(encoded); stream.flush()


def _network_record(operation, *, blocked=False, kind=None, command_sha256=None,
                    destination=None, port=None, destination_sha256=None):
    with _NETWORK_MUTEX:
        for context in tuple(_NETWORK_ACTIVE.values()):
            record = {'guard_id': context['guard_id'], 'pid': os.getpid(),
                      'monotonic_seconds': time.perf_counter(), 'operation': operation, 'blocked': blocked}
            if kind is not None: record['kind'] = kind
            if command_sha256 is not None: record['command_sha256'] = command_sha256
            if destination is not None: record['destination'] = destination
            if port is not None: record['port'] = port
            if destination_sha256 is not None: record['destination_sha256'] = destination_sha256
            _network_log(context, record)


def _network_endpoint(operation, address, family=None):
    if not _NETWORK_ACTIVE: return
    if family == getattr(socket, 'AF_UNIX', None): return
    host = address[0] if isinstance(address, (tuple, list)) and address else address
    if not _network_loopback(host):
        # Numeric endpoints are useful audit evidence. Hash arbitrary DNS
        # inputs so malformed host strings cannot place credentials in logs.
        details = {}
        try: details['destination'] = str(ipaddress.ip_address(host))
        except (ValueError, TypeError): details['destination_sha256'] = hashlib.sha256(str(host).encode()).hexdigest()
        if isinstance(address, (tuple, list)) and len(address) > 1 and type(address[1]) is int:
            details['port'] = address[1]
        _network_record(operation, blocked=True, kind='nonloopback', **details)
        raise PermissionError('ProjectX process network guard denies external networking')


def _network_audit_hook(event, args):
    if not _NETWORK_ACTIVE: return
    if event in {'socket.connect', 'socket.sendto'}:
        _network_endpoint(event, args[1], getattr(args[0], 'family', None))
    elif event in {'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        _network_endpoint(event, args[0])
    elif event == 'socket.getnameinfo':
        _network_endpoint(event, args[0])
    elif event == 'subprocess.Popen':
        command = args[1]
        fingerprint = _digest(list(command)) if isinstance(command, (list, tuple)) else None
        permitted = getattr(_NETWORK_LOCAL, 'children', ())
        # Windows audits Popen after list2cmdline serialization. Match the
        # exact authored serialized command, never parse or broaden it.
        serialized = _digest(command) if isinstance(command, str) else None
        approval = next((item for item in reversed(permitted)
                         if item['command_sha256'] == fingerprint
                         or serialized is not None and item.get('command_line_sha256') == serialized), None)
        environment = args[3]
        if approval is None or not isinstance(environment, dict) or _NETWORK_ENV not in environment:
            _network_record(event, blocked=True, kind='unapproved_child')
            raise PermissionError('ProjectX network guard denies unaudited child processes')
        _network_record('approved_child_launch', kind=approval['kind'], command_sha256=approval['command_sha256'])
    elif event in {'os.system', 'os.spawn', 'os.posix_spawn'}:
        _network_record(event, blocked=True, kind='unapproved_child')
        raise PermissionError('ProjectX network guard denies unaudited shell processes')


def _network_patch_sockets():
    if _NETWORK_PATCHES: return
    def install(owner, name, replacement):
        original = getattr(owner, name)
        _NETWORK_PATCHES.append((owner, name, original, replacement))
        setattr(owner, name, replacement)
    originals = {name: getattr(socket.socket, name) for name in ('connect', 'connect_ex', 'send', 'sendall', 'sendto')}
    def connect(instance, address):
        _network_endpoint('socket.connect', address, instance.family)
        return originals['connect'](instance, address)
    def connect_ex(instance, address):
        _network_endpoint('socket.connect_ex', address, instance.family)
        return originals['connect_ex'](instance, address)
    def send(instance, data, flags=0):
        if _NETWORK_ACTIVE:
            try: peer = instance.getpeername()
            except OSError: peer = None
            if peer is not None: _network_endpoint('socket.send', peer, instance.family)
        return originals['send'](instance, data, flags)
    def sendall(instance, data, flags=0):
        if _NETWORK_ACTIVE:
            try: peer = instance.getpeername()
            except OSError: peer = None
            if peer is not None: _network_endpoint('socket.sendall', peer, instance.family)
        return originals['sendall'](instance, data, flags)
    def sendto(instance, data, *args):
        if args: _network_endpoint('socket.sendto', args[-1], instance.family)
        return originals['sendto'](instance, data, *args)
    for name, replacement in (('connect', connect), ('connect_ex', connect_ex), ('send', send), ('sendall', sendall), ('sendto', sendto)):
        install(socket.socket, name, replacement)
    addrinfo = socket.getaddrinfo
    def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        _network_endpoint('socket.getaddrinfo', host)
        if _NETWORK_ACTIVE:
            if isinstance(host, bytes): host = host.decode('ascii')
            if host.casefold().rstrip('.') == 'localhost': host = '::1' if family == socket.AF_INET6 else '127.0.0.1'
            flags |= socket.AI_NUMERICHOST
        return addrinfo(host, port, family, type, proto, flags)
    install(socket, 'getaddrinfo', getaddrinfo)
    gethostbyname = socket.gethostbyname
    def hostbyname(host):
        _network_endpoint('socket.gethostbyname', host)
        if _NETWORK_ACTIVE and isinstance(host, str) and host.casefold().rstrip('.') == 'localhost': return '127.0.0.1'
        return gethostbyname(host)
    install(socket, 'gethostbyname', hostbyname)
    gethostbyname_ex = socket.gethostbyname_ex
    def hostbyname_ex(host):
        _network_endpoint('socket.gethostbyname_ex', host)
        if _NETWORK_ACTIVE:
            address = hostbyname(host)
            return (host, [], [address])
        return gethostbyname_ex(host)
    install(socket, 'gethostbyname_ex', hostbyname_ex)
    gethostbyaddr = socket.gethostbyaddr
    def hostbyaddr(host):
        _network_endpoint('socket.gethostbyaddr', host)
        if _NETWORK_ACTIVE: return ('localhost', [], [host])
        return gethostbyaddr(host)
    install(socket, 'gethostbyaddr', hostbyaddr)
    getnameinfo = socket.getnameinfo
    def nameinfo(address, flags):
        _network_endpoint('socket.getnameinfo', address)
        if _NETWORK_ACTIVE: flags |= socket.NI_NUMERICHOST | socket.NI_NUMERICSERV
        return getnameinfo(address, flags)
    install(socket, 'getnameinfo', nameinfo)
    # Protect existing Python TLS/HTTP connections as well as new connects.
    for name in ('send', 'sendall', 'write'):
        original = getattr(ssl.SSLSocket, name)
        def guarded_tls(instance, *args, _original=original, **kwargs):
            if _NETWORK_ACTIVE:
                try: peer = instance.getpeername()
                except OSError: peer = None
                if peer is not None: _network_endpoint('ssl.write', peer, instance.family)
            return _original(instance, *args, **kwargs)
        install(ssl.SSLSocket, name, guarded_tls)
    for owner, name in ((http.client.HTTPConnection, 'connect'), (http.client.HTTPSConnection, 'connect'),
                        (http.client.HTTPConnection, 'request'), (http.client.HTTPConnection, 'send')):
        original = getattr(owner, name)
        def guarded_http(instance, *args, _original=original, **kwargs):
            _network_endpoint('http.client', instance.host)
            return _original(instance, *args, **kwargs)
        install(owner, name, guarded_http)


def _network_install():
    global _NETWORK_HOOK_INSTALLED
    if not _NETWORK_HOOK_INSTALLED:
        sys.addaudithook(_network_audit_hook)
        _NETWORK_HOOK_INSTALLED = True
    _network_patch_sockets()


def network_guard_snapshot():
    """Report enforced Python scope without inventing native network observations."""
    with _NETWORK_MUTEX:
        records = [item for context in _NETWORK_ACTIVE.values() for item in context['records']]
        return {'pid': os.getpid(), 'monotonic_seconds': time.perf_counter(),
                'active': bool(_NETWORK_ACTIVE), 'python_audit_hook_installed': _NETWORK_HOOK_INSTALLED,
                'socket_patch_integrity': bool(_NETWORK_PATCHES) and all(getattr(owner, name) is replacement
                    for owner, name, _, replacement in _NETWORK_PATCHES),
                'blocked_attempts': sum(item['blocked'] for item in records),
                'native_egress_enforced': False, 'native_external_calls_observed': None}


def _network_child_environment():
    environment = dict(os.environ)
    environment.update(PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    with _NETWORK_MUTEX:
        if _NETWORK_ACTIVE:
            context = next(iter(_NETWORK_ACTIVE.values()))
            environment[_NETWORK_ENV] = json.dumps({'schema': _NETWORK_SCHEMA, 'guard_id': context['guard_id'],
                'audit_path': str(context['audit_path']) if context['audit_path'] is not None else None})
    return environment


@contextmanager
def _approved_network_child(command, *, kind, native=False):
    """Allow only facade-authored fixed commands at an audited launch boundary."""
    if not _NETWORK_ACTIVE:
        yield
        return
    approval = {'command_sha256': _digest(command),
                'command_line_sha256': _digest(subprocess.list2cmdline(command)) if os.name == 'nt' else None,
                'kind': kind, 'native': native}
    children = list(getattr(_NETWORK_LOCAL, 'children', ()))
    _NETWORK_LOCAL.children = children + [approval]
    _network_record('child_script_audit', kind=kind, command_sha256=approval['command_sha256'])
    try: yield
    finally: _NETWORK_LOCAL.children = children


def install_network_guard_from_environment():
    """Install the inherited guard before a supervised child's runtime begins."""
    marker = os.environ.get(_NETWORK_ENV)
    if marker is None: return network_guard_snapshot()
    try: configuration = json.loads(marker)
    except (ValueError, TypeError) as error: raise PermissionError('invalid inherited ProjectX network guard') from error
    if (not isinstance(configuration, dict) or set(configuration) != {'schema', 'guard_id', 'audit_path'}
            or configuration['schema'] != _NETWORK_SCHEMA or not isinstance(configuration['guard_id'], str)
            or len(configuration['guard_id']) != 32):
        raise PermissionError('invalid inherited ProjectX network guard')
    with _NETWORK_MUTEX:
        if configuration['guard_id'] not in _NETWORK_ACTIVE:
            path = checked_path(configuration['audit_path']) if configuration['audit_path'] is not None else None
            if path is not None: checked_path(path.parent, directory=True, must_exist=True)
            _NETWORK_ACTIVE[configuration['guard_id']] = {'guard_id': configuration['guard_id'],
                'audit_path': path, 'records': [], 'overflow': False, 'inherited': True}
            _network_install()
            _network_record('child_guard_installed', kind='python_runtime')
    return network_guard_snapshot()


@contextmanager
def network_disabled_speech(*, timeout_seconds=120, audit_path=None, development_audit=False, acceptance_revision=None, development_revision=None):
    """Guard this Python runtime and approved children; never change OS adapters.

    CPython audit hooks and socket wrappers deny nonloopback TCP/UDP/DNS/HTTP.
    Python children reinstall the marker before runtime. Fixed local SAPI code is
    hashed and uses the exact desktop token; native OS egress is not measured or
    kernel-blocked, and evidence explicitly preserves that limitation.
    """
    if type(development_audit) is not bool:
        raise ValueError('development audit selection must be boolean')
    if acceptance_revision is not None and (type(acceptance_revision) is not int or acceptance_revision not in (10, 11, 12, 13)):
        raise ValueError('Only the explicit owner-authorized Revision10/11/12/13 acceptance has a 300s route')
    if development_revision is not None and (type(development_revision) is not int or development_revision not in (12, 13)):
        raise ValueError('Only the explicit owner-authorized Revision12/13 development has a 360s route')
    if development_revision is not None and not development_audit:
        raise ValueError('A development revision requires a development audit')
    if development_audit and acceptance_revision is not None:
        raise ValueError('An acceptance cannot be labeled as a development audit')
    maximum_seconds = 360 if development_revision in (12, 13) else 300 if development_audit or acceptance_revision in (10, 11, 12, 13) else 180
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= maximum_seconds:
        raise ValueError(f'network isolation requires a 1..{maximum_seconds} second gate')
    path = checked_path(audit_path) if audit_path is not None else None
    if path is not None:
        checked_path(path.parent, directory=True, must_exist=True)
        if path.exists(): raise ValueError('network audit output must be a new file')
    identity = uuid.uuid4().hex; started = time.perf_counter()
    context = {'guard_id': identity, 'audit_path': path, 'records': [], 'overflow': False, 'inherited': False}
    previous_marker = os.environ.get(_NETWORK_ENV)
    evidence = {'schema': _NETWORK_SCHEMA, 'guard_id': identity, 'pid': os.getpid(),
        'scope': ['Python evaluator/runtime sockets', 'Python TCP/UDP/DNS/HTTP', 'facade-approved child launches'],
        'os_network_disabled': False, 'os_adapters_changed': False, 'native_egress_enforced': False,
        'native_external_calls_observed': None, 'native_sapi_script_sha256': hashlib.sha256(_SPEECH_SCRIPT.encode('utf-8')).hexdigest(),
        'local_desktop_token': _SPEECH_RECOGNIZER_ID, 'start_monotonic_seconds': started,
        'timeout_seconds': timeout_seconds, 'samples': [], 'verified': False, 'restored': False}
    if development_audit:
        evidence['development_audit'] = True
    if development_revision is not None:
        evidence['development_revision'] = development_revision
    if acceptance_revision is not None:
        evidence['acceptance_revision'] = acceptance_revision
    stop = threading.Event(); watcher = None
    def sample():
        while not stop.wait(1): evidence['samples'].append(network_guard_snapshot())
    try:
        with _NETWORK_MUTEX:
            _NETWORK_ACTIVE[identity] = context
            _network_install()
            os.environ[_NETWORK_ENV] = _network_child_environment()[_NETWORK_ENV]
            _network_record('guard_started', kind='python_runtime')
            evidence['begin'] = network_guard_snapshot()
        watcher = threading.Thread(target=sample, name='ProjectX-Network-Guard-Sampler', daemon=True)
        watcher.start()
        yield evidence
    finally:
        stop.set()
        if watcher is not None: watcher.join(timeout=2)
        try:
            with _NETWORK_MUTEX:
                evidence['end'] = network_guard_snapshot()
                _network_record('guard_ended', kind='python_runtime')
                records = list(context['records'])
                if path is not None and path.exists():
                    info = _stat(path)
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > _NETWORK_AUDIT_LIMIT:
                        raise PermissionError('network audit output changed or exceeded bounds')
                    records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
                    if not all(isinstance(item, dict) and type(item.get('pid')) is int and type(item.get('blocked')) is bool
                               and isinstance(item.get('operation'), str) for item in records):
                        raise PermissionError('invalid process network audit record')
                    records = [item for item in records if item.get('guard_id') == identity]
                    evidence['audit_sha256'] = _hash_file(path)[0]
                    evidence['audit_path'] = str(path)
                evidence['records'] = records
                evidence['blocked_attempts'] = sum(item.get('blocked') is True for item in records)
                evidence['native_sapi_launches'] = sum(item.get('operation') == 'approved_child_launch' and item.get('kind') == 'local_sapi' for item in records)
                launched = sum(item.get('operation') == 'approved_child_launch' and item.get('kind') == 'python_runtime' for item in records)
                installed = sum(item.get('operation') == 'child_guard_installed' for item in records)
                evidence['python_child_guard_launches'] = launched
                evidence['python_child_guard_installations'] = installed
                evidence['child_evidence_complete'] = launched == installed
                evidence['end_monotonic_seconds'] = time.perf_counter()
                evidence['elapsed_seconds'] = evidence['end_monotonic_seconds'] - started
                evidence['within_time_budget'] = evidence['elapsed_seconds'] <= timeout_seconds
                observed = [evidence.get('begin', {}), *evidence['samples'], evidence['end']]
                evidence['python_guard_uninterrupted'] = all(item.get('active') and item.get('python_audit_hook_installed')
                                                           and item.get('socket_patch_integrity') for item in observed)
                evidence['verified'] = (evidence['python_guard_uninterrupted'] and evidence['child_evidence_complete']
                    and evidence['within_time_budget'] and not context['overflow'] and evidence['blocked_attempts'] == 0)
        except Exception as error:
            evidence['audit_error'] = type(error).__name__
            evidence['verified'] = False
            raise
        finally:
            with _NETWORK_MUTEX:
                _NETWORK_ACTIVE.pop(identity, None)
                patches = tuple(_NETWORK_PATCHES)
                if not _NETWORK_ACTIVE:
                    for owner, name, original, replacement in reversed(patches):
                        if getattr(owner, name) is replacement: setattr(owner, name, original)
                    _NETWORK_PATCHES.clear()
                if previous_marker is None: os.environ.pop(_NETWORK_ENV, None)
                else: os.environ[_NETWORK_ENV] = previous_marker
                evidence['restored'] = (os.environ.get(_NETWORK_ENV) == previous_marker and
                    (bool(_NETWORK_ACTIVE) or all(getattr(owner, name) is original for owner, name, original, _ in patches)))


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _key(value):
    value = normalize_auth_key(value)
    if value is None:
        raise ValueError("authenticated filesystem operations require a local integrity key")
    return value


def _limits(value):
    result = dict(_LIMITS)
    if value is not None:
        if not isinstance(value, dict) or set(value) - set(result):
            raise ValueError("unknown filesystem limits")
        for name, amount in value.items():
            if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
                raise ValueError("filesystem limits must be nonnegative integers")
            result[name] = amount
    return result


def _component(name, *, git_metadata=False):
    if (not name or name in {".", ".."} or name.rstrip(" .") != name
            or any(ord(c) < 32 or c in '<>:"|?*\\/' for c in name)
            or name.split(".", 1)[0].casefold() in _DEVICES
            or name.casefold() in _KEY_NAMES
            or name.casefold() == '.git' and not git_metadata):
        raise PermissionError("unsafe or protected workspace path component")


def _relative(value, *, git_metadata=False):
    # Ordinary owner folders named Archive or XAIP_CORE are not the installation.
    # Identity/containment protection is enforced separately against actual roots.
    if not isinstance(value, str) or not value or len(value) > 4096:
        raise PermissionError("file paths must be bounded nonempty relative strings")
    parts = value.replace("\\", "/").split("/")
    for part in parts:
        _component(part, git_metadata=git_metadata)
    return "/".join(parts)


def _stat(path):
    from .containment import _checked_stat
    return _checked_stat(path)


def _guard(path, *, directory=True, must_exist=False):
    return checked_path(path, directory=directory, must_exist=must_exist)


def checked_path(value, *, directory=False, must_exist=False):
    """Check lexical aliases and every ancestor before resolving an ordinary path."""
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError("path must be nonempty")
    path = Path(value).absolute()
    for component in path.parts[1:]:
        _component(component)
    missing = False
    for ancestor in reversed((path, *path.parents)):
        try:
            info = _stat(ancestor)
        except FileNotFoundError:
            missing = True
            continue
        if missing:
            raise PermissionError("inconsistent workspace ancestry")
        if ancestor != path and not stat.S_ISDIR(info.st_mode):
            raise PermissionError("workspace ancestor must be a directory")
        if ancestor == path and directory != stat.S_ISDIR(info.st_mode):
            raise PermissionError("unexpected workspace path type")
    if must_exist and missing:
        raise FileNotFoundError("workspace path does not exist")
    return path.resolve(strict=False)


def contained_path(root_dir, relative, *, exists=True, directory=None):
    """Resolve a selected child under a checked ordinary root without basename bans."""
    return _path(_root(root_dir), relative, missing=not exists, directory=directory)


def _identity(info):
    return {"volume": info.st_dev, "inode": info.st_ino}


def _file_identity(info):
    return dict(_identity(info), mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _overlap(left, right):
    return left == right or left in right.parents or right in left.parents


def _protect(root, protected_roots):
    engine = Path(__file__).resolve().parents[3]
    if _overlap(root, engine):
        raise PermissionError("workspace overlaps the engine installation")
    for protected in protected_roots:
        path = Path(protected).absolute().resolve(strict=False)
        if _overlap(root, path):
            raise PermissionError("workspace overlaps a protected path")


def _root(value, protected_roots=()):
    root = _guard(value, directory=True, must_exist=True)
    _protect(root, protected_roots)
    return root


def _path(root, name, *, missing=True, directory=None, git_metadata=False):
    name = _relative(name, git_metadata=git_metadata)
    path = root
    for part in name.split("/"):
        if path.exists():
            with os.scandir(path) as entries:
                matches = [entry.name for entry in entries if entry.name.casefold() == part.casefold()]
            if matches and matches != [part]:
                raise PermissionError("case aliases and ambiguous workspace paths are forbidden")
        path /= part
        try:
            info = _stat(path)
        except FileNotFoundError:
            if not missing:
                raise
            continue
        if path != root / name and not stat.S_ISDIR(info.st_mode):
            raise PermissionError("workspace path ancestor is not a directory")
    if not path.resolve(strict=False).is_relative_to(root):
        raise PermissionError("workspace path escapes its root")
    if path.exists() and directory is not None:
        if stat.S_ISDIR(_stat(path).st_mode) != directory:
            raise PermissionError("workspace path has an unexpected file type")
    return path


def _windows_streams(path):
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    class StreamData(ctypes.Structure):
        _fields_ = [("size", ctypes.c_longlong), ("name", wintypes.WCHAR * 296)]
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    first = api.FindFirstStreamW
    first.argtypes = [wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(StreamData), wintypes.DWORD]
    first.restype = wintypes.HANDLE
    nxt = api.FindNextStreamW
    nxt.argtypes = [wintypes.HANDLE, ctypes.POINTER(StreamData)]
    nxt.restype = wintypes.BOOL
    api.FindClose.argtypes = [wintypes.HANDLE]
    data = StreamData()
    handle = first(str(path), 0, ctypes.byref(data), 0)
    if handle == ctypes.c_void_p(-1).value:
        error = ctypes.get_last_error()
        if error == 38:  # no streams
            return
        raise OSError(error, "cannot verify ordinary file streams")
    try:
        while True:
            if data.name != "::$DATA":
                raise PermissionError("alternate data streams are unsupported and preserved")
            if not nxt(handle, ctypes.byref(data)):
                error = ctypes.get_last_error()
                if error != 38:
                    raise OSError(error, "cannot verify ordinary file streams")
                break
    finally:
        api.FindClose(handle)


def _replaceable(path):
    _stat(path)
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    create = api.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    handle = create(str(path), 0x10000, 7, None, 3, 0x80, None)  # DELETE access, all sharing
    if handle == ctypes.c_void_p(-1).value:
        raise PermissionError("workspace file is locked against replacement")
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.CloseHandle(handle)


def _hash_file(path):
    before = _stat(path)
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    after = _stat(path)
    if _file_identity(before) != _file_identity(after) or before.st_size != size or after.st_size != size:
        raise ValueError("workspace changed while hashing")
    return digest.hexdigest(), size


def _category(name):
    path = PurePosixPath(name)
    suffix = path.suffix.casefold()
    if suffix in {".bak", ".backup"} or path.name.endswith("~"):
        return "backup"
    if suffix in {".tmp", ".pyc"} or path.name.casefold() in {".ds_store", "thumbs.db", ".directory"}:
        return "junk"
    if suffix in _DOCS:
        return "docs"
    if suffix in _DATA:
        return "data"
    if suffix in _CONFIGS:
        return "configs"
    if suffix == ".py":
        return "code"
    return "other"


def _under(name, roots):
    return any(root == "." or name == root or name.startswith(root + "/") for root in roots)


def _score(files):
    candidates = [(name, meta) for name, meta in files.items()
                  if meta["category"] in {"docs", "data", "configs", "code"}
                  and PurePosixPath(name).name.casefold() not in _GENERATED]
    if not candidates:
        return 1.0
    organized = sum("/" in name for name, _ in candidates)
    return round(organized / len(candidates), 6)


def _authenticated_audit_files(root, files, auth_key, journal_root):
    """Identify only byte-matching engine receipts, never filename lookalikes."""
    if auth_key is None and journal_root is None:
        return set()
    if auth_key is None or journal_root is None:
        raise ValueError("audit verification requires both a journal root and integrity key")
    key = _key(auth_key)
    folder = _journal_root(journal_root, root)
    verified = set()
    identity = _identity(_stat(root))
    for name, metadata in files.items():
        if metadata['sha256'] is None:
            continue
        if '/' in name or not name.casefold().startswith('structure_manifest.') or not name.casefold().endswith('.json'):
            continue
        try:
            manifest = _signed_read(_path(root, name, missing=False), key)
            if (manifest.get('schema') != 'projectx-structure-v1' or manifest.get('root') != str(root)
                    or manifest.get('root_identity') != identity):
                continue
            journal, payload, _ = _load(manifest.get('tx_id'), folder, key)
            if (payload.get('root') != str(root) or payload.get('root_identity') != identity
                    or payload.get('manifest') != name
                    or payload.get('status') not in {'files_committed', 'brain_reconciled', 'finalized'}):
                continue
            if payload['expected_files'].get(name, {}).get('sha256') != metadata['sha256']:
                continue
            verified.add(name)
            summary = payload.get('summary')
            if (summary in files and files[summary]['sha256'] is not None
                    and files[summary]['sha256'] == payload['expected_files'].get(summary, {}).get('sha256')):
                verified.add(summary)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            # Modified or unverifiable audit text is ordinary owner data again.
            continue
    return verified


def scan_directory(root_dir, *, limits=None, protected_roots=(), auth_key=None, journal_root=None,
                   read_exclude_paths=(), read_exclude_extensions=(), metadata_only=False):
    """Observe metadata and streamed hashes; never load a tree of file bytes."""
    budget = _limits(limits)
    if type(metadata_only) is not bool: raise ValueError('metadata_only must be Boolean')
    if (not isinstance(read_exclude_paths, (list, tuple)) or len(read_exclude_paths) > 10000
            or not isinstance(read_exclude_extensions, (list, tuple)) or len(read_exclude_extensions) > 10000):
        raise ValueError('read exclusions require bounded literal path and suffix lists')
    excluded_paths = list(dict.fromkeys(_relative(value) for value in read_exclude_paths))
    excluded_extensions = []
    for value in read_exclude_extensions:
        if (not isinstance(value, str) or not 2 <= len(value) <= 128 or not value.startswith('.')
                or value.endswith('.') or any(not (char.isalnum() or char in '._-') for char in value)):
            raise ValueError('read exclusion suffixes require literal dotted extensions')
        if value.casefold() not in excluded_extensions:
            excluded_extensions.append(value.casefold())
    root = _root(root_dir, protected_roots)
    root_identity = _identity(_stat(root))
    entries, directories, aliases = [], [], set()
    total = 0

    def walk(directory):
        nonlocal total
        with os.scandir(directory) as stream:
            items = sorted(stream, key=lambda entry: entry.name)
        for entry in items:
            name = entry.path[len(str(root)) + 1:].replace("\\", "/")
            _relative(name, git_metadata=entry.name.casefold() == '.git')
            alias = name.casefold()
            if alias in aliases:
                raise PermissionError("case-colliding workspace entries")
            aliases.add(alias)
            path = Path(entry.path)
            info = _stat(path)
            if stat.S_ISDIR(info.st_mode):
                directories.append(name)
                if entry.name.casefold() != ".git":
                    walk(path)
            else:
                if entry.name.casefold() == '.git':
                    raise PermissionError("Git metadata files are preserved outside workspace operations")
                _windows_streams(path)
                total += info.st_size
                entries.append((name, path, info))
                if len(entries) > budget["max_files"] or total > budget["max_bytes"]:
                    raise ValueError("workspace exceeds its file/byte budget")

    walk(root)
    names = {name for name, _, _ in entries} | set(directories)
    if any(name not in names for name in excluded_paths):
        raise PermissionError('read exclusion path is missing or uses a case alias')
    files, projects, texts, dependencies = {}, set(), {}, {}
    withheld = set()
    text_budget = 16 * 1024 ** 2
    incomplete_references = set()
    for name, path, info in entries:
        excluded = metadata_only or _under(name, excluded_paths) or name.casefold().endswith(tuple(excluded_extensions))
        if excluded:
            after = _stat(path)
            if _file_identity(info) != _file_identity(after) or info.st_size != after.st_size:
                raise ValueError('unread workspace metadata changed while scanning')
            digest, size = None, info.st_size
            withheld.add(name)
            incomplete_references.add(name)
            if _category(name) == 'code':
                dependencies[name] = {'independent': False, 'local': []}
        else:
            digest, size = _hash_file(path)
        files[name] = {"sha256": digest, "size": size, "category": _category(name),
                       "identity": _file_identity(info)}
        if PurePosixPath(name).name.casefold() in _PROJECT_MARKERS:
            projects.add(str(PurePosixPath(name).parent))
        textual = path.suffix.casefold() in {".md", ".txt", ".rst", ".py", ".ini", ".cfg", ".toml", ".yaml", ".yml", ".json", ".xml"}
        if excluded:
            continue
        if textual and (not text_budget or size > min(65536, text_budget)):
            incomplete_references.add(name)
        if textual and text_budget:
            with path.open("rb") as stream:
                data = stream.read(min(65536, text_budget))
            text_budget -= len(data)
            texts[name] = data.decode("utf-8", errors="replace")
    audit_files = _authenticated_audit_files(root, files, auth_key, journal_root)
    reference_scan_complete = not (incomplete_references - audit_files)
    references = set()
    by_base = {}
    for name in files:
        by_base.setdefault(PurePosixPath(name).name.casefold(), []).append(name)
    for name, text in texts.items():
        if name in audit_files:
            continue
        folded = text.casefold()
        referring = False
        for base, paths in by_base.items():
            if base in folded:
                targets = [path for path in paths if path != name]
                references.update(targets)
                referring = referring or bool(targets)
        if referring:
            references.add(name)
        if files[name]["category"] == "code":
            local = set()
            try:
                tree = ast.parse(text)
            except (SyntaxError, ValueError, RecursionError):
                dependencies[name] = {"independent": False, "local": []}
                continue
            independent = True
            dynamic_resources, dynamic_modules = False, False
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    independent = False
                    modules = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                               else [node.module or ""])
                    for module in modules:
                        prefix = str(PurePosixPath(name).parent)
                        relative = module.replace(".", "/")
                        for candidate in (relative + ".py", relative + "/__init__.py"):
                            candidate = candidate if prefix == "." else prefix + "/" + candidate
                            if candidate in files and candidate != name:
                                local.add(candidate)
                if isinstance(node, ast.Name) and node.id in {"open", "__file__", "Path"}:
                    independent = False
                    if node.id == "__file__":
                        dynamic_resources = True
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id in {"open", "Path"}:
                        if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
                            dynamic_resources = True
                    if (isinstance(node.func, ast.Name) and node.func.id in {"__import__", "exec", "eval"}) or (
                            isinstance(node.func, ast.Attribute) and node.func.attr in {"import_module", "exec_module", "load_module"}):
                        independent = False
                        dynamic_modules = True
            if dynamic_resources or dynamic_modules:
                parent = str(PurePosixPath(name).parent)
                local.update(path for path, meta in files.items()
                             if (parent == "." or path.startswith(parent + "/"))
                             and (dynamic_modules or meta["category"] != "code"))
            references.update(local)
            if local:
                references.add(name)
                parent = str(PurePosixPath(name).parent)
                if parent != '.' and not _under(parent, projects):
                    projects.add(parent)
            dependencies[name] = {"independent": independent, "local": sorted(local)}
    if not reference_scan_complete:
        # Unseen text may name either duplicate or a resource. Fail closed instead
        # of treating a bounded prefix as evidence of absence of references.
        references.update(name for name, meta in files.items()
                          if meta["category"] in {"docs", "data", "configs", "code", "backup"})
    if _identity(_stat(root)) != root_identity:
        raise ValueError("workspace root changed while scanning")
    for name, path, info in entries:
        if name in withheld:
            after = _stat(path)
            if _file_identity(info) != _file_identity(after) or info.st_size != after.st_size:
                raise ValueError('unread workspace metadata changed while scanning')
    duplicates = {}
    for name, meta in files.items():
        if meta['sha256'] is not None:
            duplicates.setdefault(meta["sha256"], []).append(name)
    state = {"schema": "projectx-workspace-v1", "root": str(root), "root_identity": root_identity,
             "files": files, "directories": sorted(directories), "project_roots": sorted(projects),
             "duplicates": [sorted(names) for names in duplicates.values() if len(names) > 1],
             "referenced_files": sorted(references), "code_dependencies": dependencies,
             "reference_scan_complete": reference_scan_complete,
             "audit_files": sorted(audit_files),
             "organization_score": _score(files)}
    if excluded_paths or excluded_extensions or metadata_only:
        state['read_exclusions'] = {'paths': excluded_paths, 'extensions': excluded_extensions,
                                    'withheld_files': sorted(withheld)}
    if metadata_only: state['metadata_only'] = True
    state["state_hash"] = _digest(state)
    return state


def _validate_state(state):
    if not isinstance(state, dict) or state.get("schema") != "projectx-workspace-v1":
        raise ValueError("invalid workspace state")
    body = {name: value for name, value in state.items() if name != "state_hash"}
    if state.get("state_hash") != _digest(body):
        raise ValueError("workspace state hash mismatch")
    for name in state["files"]:
        _relative(name)
    for name in state["directories"]:
        _relative(name, git_metadata=PurePosixPath(name).name.casefold() == '.git')


def _require_complete_observation(state):
    if state.get('read_exclusions') or any(meta.get('sha256') is None for meta in state['files'].values()):
        raise PermissionError('durable filesystem mutations require complete content observation without read exclusions')


def _authenticated_report_quarantine_source(state,constraints,proof):
    """Admit only an intact executed report, with no outside owner reference."""
    if proof is None: return None
    from xaip.computer_tools import read_file
    fields={'tx_id','output','generation_plan','identity','journal_root','auth_key'}
    if not isinstance(proof,dict) or set(proof)!=fields:
        raise PermissionError('invalid authenticated report quarantine proof')
    output=_relative(proof['output'])
    if constraints!={'quarantine_paths':[output],'selected_paths':[output],'preserve_backups':True}:
        raise PermissionError('authenticated report quarantine must have one exact output scope')
    root=_root(state['root'],())
    _,transaction,_=_load(proof['tx_id'],proof['journal_root'],proof['auth_key'])
    original=proof['generation_plan']
    if (not isinstance(original,dict) or original.get('plan_hash')!=_digest({k:v for k,v in original.items() if k!='plan_hash'})
            or transaction.get('status') not in ('brain_reconciled','finalized')
            or transaction.get('completed')!=len(transaction['actions']) or transaction.get('active') is not None
            or transaction.get('plan_hash')!=original.get('plan_hash')
            or transaction.get('root')!=state['root'] or original.get('root')!=state['root']
            or transaction.get('root_identity')!=state['root_identity'] or original.get('root_identity')!=state['root_identity']
            or transaction.get('before')!=original.get('before')
            or output not in transaction.get('generated_outputs',[])
            or output in (transaction.get('manifest'),transaction.get('summary'))):
        raise PermissionError('report generation is not an intact executed transaction')
    data=original.get('outputs',{}).get(output)
    if not isinstance(data,str) or not data.startswith('# XAIP verified mission report\n'):
        raise PermissionError('authenticated output is not a native mission report')
    raw=data.encode('utf-8');digest=hashlib.sha256(raw).hexdigest()
    if len(raw)>1_000_000: raise ValueError('report exceeds its bounded quarantine input')
    for actions in (original['actions'],transaction['actions']):
        generated=[action for action in actions if action['kind']=='generate' and action.get('destination')==output]
        if len(generated)!=1 or generated[0].get('after_sha256')!=digest or generated[0].get('after_size')!=len(raw):
            raise PermissionError('report generation action changed')
    current=state['files'].get(output)
    expected=transaction['expected_files'].get(output)
    if (not current or not expected or current.get('identity')!=proof['identity']
            or current.get('sha256')!=digest or current.get('size')!=len(raw)
            or expected.get('sha256')!=digest or expected.get('size')!=len(raw)
            or read_file(root,output,max_bytes=1_000_000)!=raw
            or _file_identity(_stat(_path(root,output,missing=False,directory=False)))!=proof['identity']):
        raise PermissionError('report bytes or original file identity changed')
    basename=PurePosixPath(output).name.casefold()
    for name,metadata in state['files'].items():
        if name==output or name in state.get('audit_files',[]): continue
        if PurePosixPath(name).suffix.casefold() not in {'.md','.txt','.rst','.py','.ini','.cfg','.toml','.yaml','.yml','.json','.xml'}:
            continue
        if metadata['size']>65536: raise PermissionError('outside report references exceed their bounded scan')
        if basename in read_file(root,name,max_bytes=65536).decode('utf-8',errors='replace').casefold():
            raise PermissionError('report remains referenced by another owner file')
    return output


def plan_restructure(state, *, repair_python=False, remove_junk=False, deduplicate=False,
                     constraints=None, patches=None, outputs=None, text_replacements=None,
                     authenticated_report_quarantine=None):
    """Plan conservative loose-file organization and explicitly supplied patches."""
    _validate_state(state)
    _require_complete_observation(state)
    for flag in (repair_python, remove_junk, deduplicate):
        if not isinstance(flag, bool):
            raise TypeError("filesystem planning flags must be booleans")
    constraints = copy.deepcopy(constraints or {})
    report_output=_authenticated_report_quarantine_source(state,constraints,authenticated_report_quarantine)
    if report_output is not None and (repair_python or remove_junk or deduplicate or patches or outputs or text_replacements):
        raise PermissionError('authenticated report quarantine cannot authorize other effects')
    allowed = {"preserve_backups", "preserve_python_names", "exclude", "rename_allowed", "moves", "move_order", "selected_paths", "quarantine_paths", "keep_originals", "copy_paths"}
    if not isinstance(constraints, dict) or set(constraints) - allowed:
        raise ValueError("unknown filesystem constraints")
    for flag in ("preserve_backups", "preserve_python_names", "rename_allowed", "keep_originals"):
        if flag in constraints and not isinstance(constraints[flag], bool):
            raise ValueError("filesystem preservation constraints must be booleans")
    exclusions = constraints.get("exclude", [])
    selected = constraints.get("selected_paths", [])
    selection_supplied = "selected_paths" in constraints
    quarantine = constraints.get("quarantine_paths", [])
    copied = constraints.get('copy_paths', [])
    for values in (exclusions, selected, quarantine, copied):
        if not isinstance(values, list) or len(values) > 10000:
            raise ValueError("filesystem selections must be relative path lists")
        for name in values:
            _relative(name)
    explicit = constraints.get("moves", {})
    if not isinstance(explicit, dict) or len(explicit) > 10000:
        raise ValueError("explicit moves must be a bounded relative path mapping")
    if len(set(copied)) != len(copied) or not set(copied).issubset(explicit):
        raise ValueError('copy paths must name distinct explicit destination sources')
    move_order = constraints.get('move_order')
    if move_order is not None:
        if (not isinstance(move_order, list) or len(move_order) > 10000
                or any(not isinstance(name, str) for name in move_order)
                or len(move_order) != len(explicit) or len(set(move_order)) != len(move_order)
                or set(move_order) != set(explicit)):
            raise ValueError('explicit move order must name every exact move source once')
    files, projects = state["files"], state["project_roots"]
    references = set(state["referenced_files"]) | set(state.get("audit_files", []))
    directories = set(state["directories"])
    for name in selected:
        if name not in files and name not in directories:
            raise PermissionError("selected path is missing or uses a case alias")
    occupied = {name.casefold() for name in files} | {name.casefold() for name in directories}
    actions, created = [], set()
    patches = {} if patches is None else copy.deepcopy(patches)
    if not isinstance(patches, dict) or (patches and not repair_python):
        raise ValueError("replacement patches require explicit Python repair")
    if patches and (sum(meta["size"] for name, meta in files.items() if name.endswith(".py")) > 16 * 1024 ** 2
                    or sum(len(text.encode("utf-8")) for text in patches.values() if isinstance(text, str)) > 16 * 1024 ** 2):
        raise ValueError("Python repair exceeds its bounded working set")
    text_replacements = {} if text_replacements is None else copy.deepcopy(text_replacements)
    if (not isinstance(text_replacements, dict) or len(text_replacements) > 10000
            or not all(isinstance(name, str) and isinstance(text, str)
                       for name, text in text_replacements.items())):
        raise ValueError("text replacements require a bounded relative path to UTF-8 text mapping")
    if sum(len(text.encode('utf-8')) for text in text_replacements.values()) > 16 * 1024 ** 2:
        raise ValueError("text replacements exceed the bounded working set")
    for name in text_replacements:
        _relative(name)
        if name not in files:
            raise ValueError("text replacement requires an existing exact file path")
        if name.casefold().endswith('.py'):
            raise ValueError("Python repair requires verified patches, not text replacements")
        if name in state.get('audit_files', []):
            raise PermissionError("authenticated transaction evidence cannot be replaced as owner text")
    replacements = {**patches, **text_replacements}
    if constraints.get('keep_originals') and (replacements or quarantine or remove_junk or deduplicate):
        raise ValueError('Keeping originals supports destination copies; split repair or quarantine into an explicit separate task')
    outputs = {} if outputs is None else copy.deepcopy(outputs)
    if not isinstance(outputs, dict) or len(outputs) > 10000 or not all(isinstance(text, str) for text in outputs.values()):
        raise ValueError("requested outputs must be a bounded relative path to UTF-8 text mapping")
    if sum(len(text.encode("utf-8")) for text in outputs.values()) > 16 * 1024 ** 2:
        raise ValueError("requested output text exceeds its bounded working set")

    def eligible(name):
        return (not _under(name, projects) and (name not in references or name==report_output) and not _under(name, exclusions)
                and (not selection_supplied or _under(name, selected)))

    def destination(name, dest, *, strict=False):
        _relative(dest)
        if dest == name:
            return False
        if (name is not None and _under(dest, projects)) or _under(dest, exclusions):
            raise PermissionError("destination overlaps a preserved project or exclusion")
        if dest.casefold() in occupied:
            if strict:
                raise ValueError("explicit destination collides with existing data")
            return False
        parent = PurePosixPath(dest).parent
        parts = [] if str(parent) == "." else list(parent.parts)
        for index in range(1, len(parts) + 1):
            directory = "/".join(parts[:index])
            known_directories = {path.casefold() for path in directories | created}
            if directory.casefold() in occupied and directory.casefold() not in known_directories:
                if strict:
                    raise ValueError("destination ancestor is an existing or planned file")
                return False
            matches = [path for path in directories | created if path.casefold() == directory.casefold()]
            if matches and matches != [directory]:
                raise PermissionError("destination directory uses a case alias")
        for index in range(1, len(parts) + 1):
            directory = "/".join(parts[:index])
            if directory not in directories:
                created.add(directory)
                occupied.add(directory.casefold())
        occupied.add(dest.casefold())
        if name is not None:
            meta = files[name]
            copying = constraints.get('keep_originals') or name in copied
            actions.append({"kind": "copy" if copying else "move",
                            "source": name, "destination": dest,
                            "sha256": meta["sha256"], "after_sha256": meta["sha256"], "size": meta["size"],
                            **({'after_size': meta['size']} if copying else {})})
        return True

    for name, dest in (sorted(explicit.items()) if move_order is None else [(name, explicit[name]) for name in move_order]):
        _relative(name)
        _relative(dest)
        if name not in files or not eligible(name) or files[name]["category"] == "backup":
            raise PermissionError("explicit source is missing or has a preserved reference role")
        if PurePosixPath(name).name != PurePosixPath(dest).name and (
                not constraints.get("rename_allowed", False) or files[name]["category"] == "code"):
            raise PermissionError("explicit move would rename a preserved filename")
        if name in replacements:
            raise ValueError("a file cannot be moved and replaced in one plan")
        destination(name, dest, strict=True)
    for name, text in sorted(replacements.items()):
        _relative(name)
        if name not in files or (name in patches and not name.casefold().endswith(".py")) or not isinstance(text, str):
            raise ValueError("verified patches must replace existing Python files with UTF-8 text")
        if _under(name, exclusions) or (selection_supplied and not _under(name, selected)):
            raise PermissionError("patch violates an owner selection or exclusion")
        data = text.encode("utf-8")
        new_hash = hashlib.sha256(data).hexdigest()
        if new_hash != files[name]["sha256"]:
            actions.append({"kind": "replace", "source": name, "destination": name,
                            "sha256": files[name]["sha256"], "after_sha256": new_hash,
                            "size": files[name]["size"], "after_size": len(data), "text": text})
    redundant = set()
    for name in quarantine:
        if name not in files or not eligible(name) or files[name]["category"] == "backup":
            raise PermissionError("explicit quarantine source is missing or has a preserved data role")
        if name in explicit or name in replacements:
            raise ValueError("a source cannot be quarantined and moved or repaired in one plan")
    if deduplicate:
        for group in state["duplicates"]:
            safe = sorted(name for name in group if eligible(name) and name not in explicit and name not in replacements
                          and files[name]["category"] in {"docs", "data"})
            redundant.update(safe[1:])
    for name, meta in sorted(files.items()):
        if name in explicit or name in replacements or not eligible(name):
            continue
        if name in quarantine or name in redundant or (remove_junk and meta["category"] == "junk"):
            actions.append({"kind": "quarantine", "source": name, "destination": None,
                            "sha256": meta["sha256"], "after_sha256": None, "size": meta["size"],
                            "reason": ("explicit_owner_quarantine" if name in quarantine else
                                       "exact_standalone_duplicate" if name in redundant else "explicit_disposable_cleanup")})
            continue
        if "/" in name or PurePosixPath(name).name.casefold() in _GENERATED:
            continue
        category = meta["category"]
        if category == "code":
            if not state["code_dependencies"].get(name, {}).get("independent", False):
                continue
            category = "src"
        if category in {"docs", "data", "configs", "src"}:
            destination(name, category + "/" + name)
    for name, text in sorted(outputs.items()):
        _relative(name)
        destination(None, name, strict=True)
        data = text.encode("utf-8")
        actions.append({"kind": "generate", "destination": name,
                        "after_sha256": hashlib.sha256(data).hexdigest(), "after_size": len(data), "text": text,
                        "reason": "explicit_owner_output"})
    plan = {"schema": "projectx-file-plan-v1", "root": state["root"], "root_identity": state["root_identity"],
            "before": copy.deepcopy(state), "actions": actions,
            "created_directories": sorted(created, key=lambda name: (name.count("/"), name)),
            "constraints": constraints,
            "options": {"repair_python": repair_python, "remove_junk": remove_junk, "deduplicate": deduplicate},
            "patches": patches, "outputs": outputs,
            "summary": {"action_count": len(actions), "repair_applied": any(a["kind"] == "replace" and a["source"] in patches for a in actions),
                        "repair_unavailable": repair_python and not patches,
                        "preserve_backups": True, "preserve_python_names": True,
                        "quarantined": sum(a["kind"] == "quarantine" for a in actions)}}
    if text_replacements:
        plan['text_replacements'] = text_replacements
        plan['summary']['text_replacements_applied'] = sum(
            a['kind'] == 'replace' and a['source'] in text_replacements for a in actions)
    if report_output is not None:
        if len(actions)!=1 or actions[0]['kind']!='quarantine' or actions[0]['source']!=report_output:
            raise PermissionError('authenticated report quarantine exceeded its exact scope')
        actions[0]['source_identity']=copy.deepcopy(state['files'][report_output]['identity'])
        authorization={'schema':'projectx-generated-report-quarantine-v1',
                       'original_tx_id':authenticated_report_quarantine['tx_id'],
                       'original_plan_hash':authenticated_report_quarantine['generation_plan']['plan_hash'],
                       'generation_plan':copy.deepcopy(authenticated_report_quarantine['generation_plan']),
                       'output':report_output,'scope_sha256':_digest(plan)}
        authorization['hmac_sha256']=hmac.new(_key(authenticated_report_quarantine['auth_key']),
            _canonical(authorization),hashlib.sha256).hexdigest()
        plan['report_quarantine_authorization']=authorization
    plan["plan_hash"] = _digest(plan)
    return plan


def _envelope(payload, key):
    return {"payload": payload, "hmac_sha256": hmac.new(key, _canonical(payload), hashlib.sha256).hexdigest()}


def _recovery_budget(journal_dir, recovery_root, recovery_limits):
    if recovery_root is None and recovery_limits is None: return None
    if (recovery_root is None or not isinstance(recovery_limits, dict)
            or set(recovery_limits) != {'max_files', 'max_bytes'}
            or type(recovery_limits['max_files']) is not int or not 1 <= recovery_limits['max_files'] <= 60
            or type(recovery_limits['max_bytes']) is not int or not 1 <= recovery_limits['max_bytes'] <= 64 * 1024 ** 2):
        raise ValueError('bound recovery requires at most 60 files and strictly less than 64 MiB')
    root = _journal_root(recovery_root)
    if not journal_dir.is_relative_to(root): raise PermissionError('journal is outside its bound recovery category')
    return dict(recovery_limits, root=root)


def _recovery_usage(root):
    count = total = 0
    if root.exists():
        pending = [root]
        while pending:
            directory = pending.pop()
            with os.scandir(directory) as entries:
                for entry in entries:
                    info = _stat(Path(entry.path))
                    if stat.S_ISDIR(info.st_mode): pending.append(Path(entry.path))
                    elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                        count += 1; total += info.st_size
                    else: raise PermissionError('recovery category contains unsupported entries')
    return {'files': count, 'bytes': total}


def _recovery_preflight(budget, *, extra_files=0, extra_bytes=0):
    if budget is None: return
    used = _recovery_usage(budget['root'])
    if used['files'] + extra_files > budget['max_files'] or used['bytes'] + extra_bytes >= budget['max_bytes']:
        raise ValueError('bound recovery file or byte ceiling exceeded before effects')
    brain = _owning_brain(budget['root'])
    if brain is not None:
        check_projectx_capacity(brain, extra_files=extra_files, extra_bytes=max(0, extra_bytes))


def _signed_write(path, payload, key, recovery_budget=None):
    def stamp(candidate):
        try:
            info = _stat(candidate)
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(info.st_mode):
            raise PermissionError("journal replacements require ordinary files")
        return dict(_file_identity(info), size=info.st_size)

    data = _canonical(_envelope(payload, key))
    temporary = path.with_name(path.name + ".pending")
    previous = stamp(path)
    if temporary.exists():
        _stat(temporary)
    # Count the old journal and temporary replacement simultaneously. A prior
    # incomplete temporary is replaced, not counted twice, and never deleted here.
    _recovery_preflight(recovery_budget, extra_files=0 if temporary.exists() else 1,
                        extra_bytes=len(data) - (temporary.stat().st_size if temporary.exists() else 0))
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    pending = stamp(temporary)
    delays = (0.01, 0.02, 0.04, 0.08)
    for attempt in range(len(delays) + 1):
        if stamp(path) != previous or stamp(temporary) != pending:
            raise ValueError("journal files changed during replacement or sharing retry")
        try:
            os.replace(temporary, path)
            return
        except OSError as error:
            # Windows readers that omit FILE_SHARE_DELETE produce WinError 5
            # for this rename. Retry only internal journal publication, with
            # pinned ordinary-file identities and a total 150ms wait ceiling.
            if os.name != "nt" or getattr(error, "winerror", None) not in {5, 32, 33} or attempt == len(delays):
                raise
            time.sleep(delays[attempt])


def _signed_read(path, key):
    _stat(path)
    if path.stat().st_size > 32 * 1024 ** 2:
        raise ValueError("recovery manifest exceeds its bounded size")
    try:
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        payload = data["payload"]
        expected = hmac.new(key, _canonical(payload), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(data["hmac_sha256"], expected):
            raise PermissionError("filesystem recovery authentication failed")
        return payload
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise PermissionError("invalid authenticated filesystem recovery manifest") from error


def _signed_write_dispatch(path, payload, key, recovery_budget):
    """Preserve legacy journal writers without omitting bound recovery checks."""
    writer = _signed_write
    if recovery_budget is None:
        return writer(path, payload, key)
    try:
        signature = inspect.signature(writer, follow_wrapped=False)
    except (TypeError, ValueError):
        return writer(path, payload, key, recovery_budget)
    try:
        signature.bind(path, payload, key, recovery_budget)
    except TypeError:
        signature.bind(path, payload, key)
        temporary = path.with_name(path.name + ".pending")
        exists = temporary.exists()
        if exists:
            _stat(temporary)
        data = _canonical(_envelope(payload, key))
        _recovery_preflight(recovery_budget, extra_files=0 if exists else 1,
                            extra_bytes=len(data) - (temporary.stat().st_size if exists else 0))
        return writer(path, payload, key)
    return writer(path, payload, key, recovery_budget)


def _journal_root(value, root=None):
    path = _guard(value, directory=True)
    _protect(path, ())
    if root is not None and _overlap(path, root):
        raise PermissionError("recovery journal must be outside the target")
    return path


def _tx_path(tx_id, journal_root):
    if not isinstance(tx_id, str) or len(tx_id) != 32 or any(char not in "0123456789abcdef" for char in tx_id):
        raise ValueError("invalid filesystem transaction id")
    path = _guard(journal_root / tx_id, directory=True, must_exist=True)
    return path / "journal.json"


def _blob(folder, digest):
    if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("invalid recovery content hash")
    path = folder / "blobs" / (digest + ".blob")
    _guard(path, directory=False)
    return path


def _copy_blob(source, dest, expected):
    digest = hashlib.sha256()
    with source.open("rb") as incoming, dest.open("xb") as outgoing:
        while True:
            chunk = incoming.read(_CHUNK)
            if not chunk:
                break
            outgoing.write(chunk)
            digest.update(chunk)
        outgoing.flush()
        os.fsync(outgoing.fileno())
    if digest.hexdigest() != expected:
        raise ValueError("streamed backup hash mismatch")


def _text_blob(folder, text):
    data = text.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    path = _blob(folder, digest)
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    return digest, len(data)


def _file_map(state):
    return {name: {"sha256": meta["sha256"], "size": meta["size"]} for name, meta in state["files"].items()}


def _expected(plan):
    files = _file_map(plan["before"])
    for action in plan["actions"]:
        source = action.get("source")
        if action["kind"] == "move":
            files[action["destination"]] = files.pop(source)
        elif action["kind"] == "copy":
            files[action['destination']] = dict(files[source])
        elif action["kind"] == "quarantine":
            files.pop(source)
        elif action["kind"] == "replace":
            files[source] = {"sha256": action["after_sha256"], "size": action["after_size"]}
        elif action["kind"] == "generate":
            files[action["destination"]] = {"sha256": action["after_sha256"], "size": action["after_size"]}
    return files


def _unique_output(name, occupied):
    path = PurePosixPath(name)
    candidate, index = name, 0
    while candidate.casefold() in occupied:
        index += 1
        candidate = path.stem + "." + str(index) + path.suffix
    occupied.add(candidate.casefold())
    return candidate


def _disk_bytes(root):
    if not root.exists():
        return 0
    total = 0
    def walk(directory):
        nonlocal total
        with os.scandir(directory) as entries:
            for entry in entries:
                info = _stat(Path(entry.path))
                if stat.S_ISDIR(info.st_mode):
                    walk(Path(entry.path))
                else:
                    total += info.st_size
    walk(root)
    return total


def _same_snapshot(left, right):
    # Caller-generated state hashes authenticate no preservation claims. Compare
    # every observed role against a fresh scan, including authenticated audits.
    fields = ("schema", "root", "root_identity", "files", "directories", "project_roots", "duplicates",
              "referenced_files", "code_dependencies", "reference_scan_complete", "audit_files", "organization_score")
    return all(left.get(name) == right.get(name) for name in fields)


def _progress(callback, event, payload, step=None):
    if callback is not None:
        callback({"event": event, "tx_id": payload["tx_id"], "status": payload["status"], "step": step})


def _stage(root, folder, digest, stage_name, *, resume=False):
    stage = _path(root, stage_name)
    if stage.exists():
        if resume and _hash_file(stage)[0] == digest:
            return stage
        raise ValueError("target-local staging collision")
    _copy_blob(_blob(folder, digest), stage, digest)
    return stage


def _apply(root, folder, action):
    kind = action["kind"]
    if kind == "mkdir":
        path = _path(root, action["destination"], directory=True)
        if path.exists():
            raise ValueError("planned directory already exists")
        stage = _path(root, action["directory_stage"], missing=False, directory=True)
        if not action.get("identity") or _identity(_stat(stage)) != action["identity"]:
            raise ValueError("directory staging identity changed before publication")
        os.replace(stage, path)
        return
    if kind in {"move", "copy", "quarantine", "replace"}:
        source = _path(root, action["source"], missing=False, directory=False)
        if _hash_file(source)[0] != action["sha256"]:
            raise ValueError("source changed before action")
        _replaceable(source)
    if kind == "move":
        destination = _path(root, action["destination"], directory=False)
        if destination.exists():
            raise ValueError("move destination collision")
        os.replace(source, destination)
    elif kind == "quarantine":
        # The authenticated original is already durably streamed outside target.
        if action.get('source_identity') is not None and _file_identity(_stat(source))!=action['source_identity']:
            raise ValueError('authenticated report identity changed before quarantine')
        source.unlink()
    elif kind in {"replace", "generate", "copy"}:
        destination = _path(root, action["destination"], directory=False)
        if kind in {"generate", "copy"} and destination.exists():
            raise ValueError("generated output collision")
        stage = _stage(root, folder, action["after_sha256"], action["stage"])
        os.replace(stage, destination)
    else:
        raise ValueError("unknown journal operation")


def execute_plan(plan, *, journal_root, auth_key, limits=None, protected_roots=(), progress_callback=None,
                 recovery_limits=None, recovery_root=None):
    """Prepare all backups, journal effects, verify, and return a commit receipt."""
    key, budget = _key(auth_key), _limits(limits)
    if not isinstance(plan, dict) or plan.get("schema") != "projectx-file-plan-v1":
        raise ValueError("invalid filesystem plan")
    body = {name: value for name, value in plan.items() if name != "plan_hash"}
    if plan.get("plan_hash") != _digest(body):
        raise ValueError("filesystem plan hash mismatch")
    authorization=plan.get('report_quarantine_authorization')
    if authorization is not None:
        if (not isinstance(authorization,dict)
                or set(authorization)!={'schema','original_tx_id','original_plan_hash','generation_plan','output','scope_sha256','hmac_sha256'}
                or not isinstance(authorization.get('hmac_sha256'),str)):
            raise PermissionError('invalid authenticated report quarantine authorization')
        signed={name:value for name,value in authorization.items() if name!='hmac_sha256'}
        scope={name:value for name,value in body.items() if name!='report_quarantine_authorization'}
        if (authorization.get('schema')!='projectx-generated-report-quarantine-v1'
                or authorization.get('scope_sha256')!=_digest(scope)
                or not hmac.compare_digest(authorization.get('hmac_sha256',''),hmac.new(_key(auth_key),_canonical(signed),hashlib.sha256).hexdigest())
                or len(plan['actions'])!=1 or plan['actions'][0]['kind']!='quarantine'
                or plan['actions'][0].get('source')!=authorization.get('output')):
            raise PermissionError('authenticated report quarantine authorization changed')
        original=read_transaction(authorization['original_tx_id'],journal_root=journal_root,auth_key=auth_key)
        if original.get('status') not in ('brain_reconciled','finalized') or original.get('plan_hash')!=authorization['original_plan_hash']:
            raise PermissionError('authenticated report generation is no longer executable')
    _validate_state(plan["before"])
    _require_complete_observation(plan['before'])
    root = _root(plan["root"], protected_roots)
    journal_dir = _journal_root(journal_root, root)
    recovery_budget = _recovery_budget(journal_dir, recovery_root, recovery_limits)
    current = scan_directory(root, limits=budget, protected_roots=protected_roots,
                             auth_key=key, journal_root=journal_dir)
    if not _same_snapshot(plan["before"], current) or _identity(_stat(root)) != plan["root_identity"]:
        raise ValueError("filesystem plan is stale or its root was replaced")
    report_proof=None
    if authorization is not None:
        report_proof={'tx_id':authorization['original_tx_id'],'output':authorization['output'],
                      'generation_plan':authorization['generation_plan'],
                      'identity':plan['actions'][0]['source_identity'],
                      'journal_root':journal_dir,'auth_key':auth_key}
    canonical = plan_restructure(current, constraints=plan["constraints"], patches=plan["patches"],
                                 outputs=plan["outputs"], text_replacements=plan.get('text_replacements'),
                                 authenticated_report_quarantine=report_proof, **plan["options"])
    if canonical != plan:
        raise ValueError("filesystem plan is not grounded in the freshly observed preservation roles")
    if not plan["actions"]:
        return {"status": "noop", "changes": [], "verification": {"passed": True},
                "before_score": current["organization_score"], "after_score": current["organization_score"]}
    for action in plan["actions"]:
        if action.get("source"):
            _replaceable(_path(root, action["source"], missing=False, directory=False))
        if action["destination"] is not None:
            _path(root, action["destination"], directory=False)
    expected = _expected(plan)
    tx_id = uuid.uuid4().hex
    occupied = ({name.casefold() for name in expected} | {name.casefold() for name in current["directories"]}
                | {name.casefold() for name in plan["created_directories"]})
    manifest_name = _unique_output("STRUCTURE_MANIFEST.json", occupied)
    summary_name = _unique_output("CLEANUP_SUMMARY.md", occupied)
    requested_outputs = list(plan['outputs'])
    if (len(requested_outputs) > budget['max_files']
            or len({name.casefold() for name in requested_outputs}) != len(requested_outputs)
            or set(requested_outputs) != {a['destination'] for a in plan['actions'] if a['kind'] == 'generate'}):
        raise ValueError('every authorized output must have one grounded generate action')
    for name in requested_outputs:
        if _relative(name) != name: raise ValueError('generated output paths must be canonical')
        _path(root, name, directory=False)
    generated_outputs = requested_outputs + [manifest_name, summary_name]
    manifest_payload = {"schema": "projectx-structure-v1", "tx_id": tx_id, "root": str(root),
                        "root_identity": plan["root_identity"], "files": copy.deepcopy(expected),
                        "constraints": plan["constraints"], "generated_outputs": generated_outputs}
    manifest_text = _canonical(_envelope(manifest_payload, key)).decode("utf-8") + "\n"
    summary_text = ("# ProjectX workspace changes\n\n"
                    + str(len(plan["actions"])) + " verified planned changes.\n"
                    + "Original filenames, backups, project subtrees and reference roles are preserved.\n"
                    + "Disposable and redundant files remain in authenticated recovery storage.\n"
                    + "Organization score describes layout; file hashes and path checks verify success.\n")
    if (len(expected) + 2 > budget["max_files"] or sum(meta["size"] for meta in expected.values())
            + len(manifest_text.encode("utf-8")) + len(summary_text.encode("utf-8")) > budget["max_bytes"]):
        raise ValueError("planned outputs exceed the target file/byte budget")
    backup_hashes = {action["sha256"]: action["size"] for action in plan["actions"] if action.get("sha256")}
    required = sum(backup_hashes.values()) + len(manifest_text.encode("utf-8")) + len(summary_text.encode("utf-8"))
    required += sum(action.get("after_size", 0) for action in plan["actions"] if action["kind"] in {"replace", "generate", "copy"})
    overhead = len(_canonical(plan)) * 3 + 65536
    required += overhead
    new_hashes = set(backup_hashes) | {action['after_sha256'] for action in plan['actions'] if action.get('after_sha256')}
    new_hashes.update(hashlib.sha256(text.encode('utf-8')).hexdigest() for text in (manifest_text, summary_text))
    # Unique blobs, one retained signed journal, one coexisting replacement.
    bound_required = max(required, required - overhead + len(_canonical(plan)) * 8 + 65536)
    _brain_effect_preflight(root, plan['actions'], audit_files=2,
        audit_bytes=len(manifest_text.encode('utf-8')) + len(summary_text.encode('utf-8')),
        recovery_files=len(new_hashes) + 2, recovery_bytes=bound_required, evidence_bytes=len(_canonical(plan)))
    _recovery_preflight(recovery_budget, extra_files=len(new_hashes) + 2, extra_bytes=bound_required)
    if _disk_bytes(journal_dir) + required > budget["max_recovery_bytes"]:
        raise ValueError("recovery storage quota exceeded before effects")
    ancestor = journal_dir
    while not ancestor.exists():
        ancestor = ancestor.parent
    if shutil.disk_usage(ancestor).free < required:
        raise ValueError("insufficient free recovery space")
    if shutil.disk_usage(root).free < max(required - sum(backup_hashes.values()), _CHUNK):
        raise ValueError("insufficient free target staging space")
    journal_dir.mkdir(parents=True, exist_ok=True)
    folder = journal_dir / tx_id
    folder.mkdir()
    (folder / "blobs").mkdir()
    journal = folder / "journal.json"
    # No effects on the target occur until every original and replacement is flushed.
    for action in plan["actions"]:
        if not action.get("source"):
            continue
        source = _path(root, action["source"], missing=False, directory=False)
        blob = _blob(folder, action["sha256"])
        if not blob.exists():
            _copy_blob(source, blob, action["sha256"])
    actions = [{"kind": "mkdir", "destination": name} for name in plan["created_directories"]]
    actions += copy.deepcopy(plan["actions"])
    for action in actions:
        if action["kind"] in {"replace", "generate"}:
            digest, size = _text_blob(folder, action.pop("text"))
            if digest != action["after_sha256"] or size != action["after_size"]:
                raise ValueError("verified replacement content changed")
    for name, text in ((manifest_name, manifest_text), (summary_name, summary_text)):
        digest, size = _text_blob(folder, text)
        actions.append({"kind": "generate", "destination": name, "after_sha256": digest, "after_size": size})
        expected[name] = {"sha256": digest, "size": size}
    for index, action in enumerate(actions):
        if action["kind"] == "mkdir":
            action["directory_stage"] = ".projectx-" + tx_id + "-" + str(index) + ".dir-stage"
        if action["kind"] in {"replace", "generate", "copy"}:
            action["stage"] = ".projectx-" + tx_id + "-" + str(index) + ".stage"
        if action["kind"] in {"replace", "quarantine"}:
            action["restore_stage"] = ".projectx-" + tx_id + "-restore-" + str(index) + ".stage"
    payload = {"schema": "projectx-file-journal-v1", "tx_id": tx_id, "root": str(root),
               "root_identity": plan["root_identity"], "before": plan["before"], "actions": actions,
               "expected_files": expected, "manifest": manifest_name, "summary": summary_name,
               "generated_outputs": generated_outputs,
               "status": "prepared", "completed": 0, "active": None, "plan_hash": plan["plan_hash"]}
    _signed_write(journal, payload, key, recovery_budget)
    _progress(progress_callback, "prepared", payload)
    for index, action in enumerate(actions):
        if _identity(_stat(root)) != payload["root_identity"]:
            raise ValueError("workspace root changed during execution")
        payload.update(status="applying", active=index)
        _signed_write(journal, payload, key, recovery_budget)
        _progress(progress_callback, "before_action", payload, index)
        if action["kind"] == "mkdir":
            # The signed intent names a private empty staging directory. Persist
            # its filesystem identity before its atomic publication at the owner
            # destination; an exit after publication can therefore identify it.
            stage = _path(root, action["directory_stage"], directory=True)
            if stage.exists():
                raise ValueError("directory staging collision")
            stage.mkdir()
            action["identity"] = _identity(_stat(stage))
            _signed_write(journal, payload, key, recovery_budget)
        _apply(root, folder, action)
        payload.update(completed=index + 1, active=None)
        _signed_write(journal, payload, key, recovery_budget)
        _progress(progress_callback, "after_action", payload, index)
    observed = scan_directory(root, limits=budget, protected_roots=protected_roots)
    if _file_map(observed) != expected or not set(current["directories"]).issubset(observed["directories"]):
        raise ValueError("independent file/path verification failed")
    target_manifest = _signed_read(_path(root, manifest_name, missing=False), key)
    if target_manifest != manifest_payload:
        raise ValueError("generated structure manifest verification failed")
    verification = {"passed": True, "file_count": len(expected), "path_hash": _digest(expected),
                    "manifest_sha256": expected[manifest_name]["sha256"], "constraints_compliant": True,
                    "root_identity": observed["root_identity"]}
    payload.update(status="verified", verification=verification)
    _signed_write(journal, payload, key, recovery_budget)
    _progress(progress_callback, "verified", payload)
    receipt = {"status": "files_committed", "tx_id": tx_id, "changes": copy.deepcopy(plan["actions"]),
               "verification": verification, "before_score": current["organization_score"],
               "after_score": observed["organization_score"], "journal": str(journal),
               "root": str(root), "root_identity": observed["root_identity"], "files": expected}
    # Repair source text is data, but need not be duplicated in public receipts.
    for action in receipt["changes"]:
        action.pop("text", None)
    payload.update(status="files_committed", receipt=receipt)
    _signed_write(journal, payload, key, recovery_budget)
    _progress(progress_callback, "files_committed", payload)
    return receipt


def _load(tx_id, journal_root, auth_key):
    key = _key(auth_key)
    journal_dir = _journal_root(journal_root)
    journal = _tx_path(tx_id, journal_dir)
    payload = _signed_read(journal, key)
    if payload.get("schema") != "projectx-file-journal-v1" or payload.get("tx_id") != tx_id:
        raise PermissionError("filesystem journal identity mismatch")
    return journal, payload, key


def read_transaction(tx_id, *, journal_root, auth_key):
    """Return authenticated metadata for coordinator checkpoint reconciliation."""
    _, payload, _ = _load(tx_id, journal_root, auth_key)
    return copy.deepcopy(payload)


def list_transactions(*, journal_root, auth_key):
    key = _key(auth_key)
    directory = _journal_root(journal_root)
    if not directory.exists():
        return []
    result = []
    with os.scandir(directory) as entries:
        names = sorted(entry.name for entry in entries if entry.is_dir(follow_symlinks=False))
    for tx_id in names:
        if len(tx_id) == 32 and all(char in "0123456789abcdef" for char in tx_id):
            journal = _tx_path(tx_id, directory)
            if journal.exists():
                result.append(read_transaction(tx_id, journal_root=directory, auth_key=key))
    return result


def _match(path, digest):
    if not path.exists():
        return False
    return _hash_file(path)[0] == digest


def _move_identity_matches(path, payload, action):
    # Original file identity is already in the signed pre-effect snapshot, even
    # for a rename published before its completion journal write. Timestamps are
    # scan freshness metadata; only volume/inode identify the moved object.
    metadata = payload["before"]["files"].get(action["source"], {})
    identity = metadata.get("identity")
    if not isinstance(identity, dict):
        return False
    pin = {name: identity.get(name) for name in ("volume", "inode")}
    if any(type(value) is not int for value in pin.values()) or pin["inode"] <= 0:
        return False
    return _identity(_stat(path)) == pin


def _undo_preflight(root, folder, payload):
    # Inspect the entire undo before any mutation: a known conflict is never partial.
    states, conflicts = [], []
    affected = {action["source"] for action in payload["actions"] if "source" in action}
    for name, meta in payload["before"]["files"].items():
        if name not in affected:
            path = _path(root, name, directory=False)
            if not path.exists() or not _match(path, meta["sha256"]):
                conflicts.append(name)
    for name in payload["before"]["directories"]:
        path = _path(root, name, directory=True,
                     git_metadata=PurePosixPath(name).name.casefold() == '.git')
        if not path.exists():
            conflicts.append(name)
    for action in payload["actions"]:
        kind = action["kind"]
        for digest in (action.get("sha256"), action.get("after_sha256")):
            if digest is not None and _hash_file(_blob(folder, digest))[0] != digest:
                raise PermissionError("authenticated recovery blob hash mismatch")
        if kind == "mkdir":
            path = _path(root, action["destination"], directory=True)
            applied = path.exists()
            if applied and (not action.get("identity") or _identity(_stat(path)) != action["identity"]):
                conflicts.append(action["destination"])
            if action.get("directory_stage"):
                stage = _path(root, action["directory_stage"], directory=True)
                if stage.exists():
                    with os.scandir(stage) as entries:
                        empty = next(entries, None) is None
                    # An identity-less stage may be the mkdir-to-journal window.
                    # Only the signed private intent's exact empty contents match;
                    # foreign contents or a replaced known identity conflict.
                    if (not empty or applied or action.get("identity") and _identity(_stat(stage)) != action["identity"]):
                        conflicts.append(action["directory_stage"])
            states.append(applied)
            continue
        source = _path(root, action["source"], directory=False) if "source" in action else None
        destination = _path(root, action["destination"], directory=False) if action.get("destination") else None
        if kind == "move":
            if (source.exists() and not destination.exists() and _match(source, action["sha256"])
                    and _move_identity_matches(source, payload, action)):
                applied = False
            elif (not source.exists() and _match(destination, action["after_sha256"])
                    and _move_identity_matches(destination, payload, action)):
                applied = True
            else:
                conflicts.append(action["source"] if source.exists() else
                                 action["destination"] if destination.exists() else action["source"])
                applied = False
        elif kind == "quarantine":
            applied = not source.exists()
            if not applied and not _match(source, action["sha256"]):
                conflicts.append(action["source"])
        elif kind == "replace":
            applied = _match(source, action["after_sha256"])
            if not applied and not _match(source, action["sha256"]):
                conflicts.append(action["source"])
        elif kind in {"generate", "copy"}:
            applied = destination.exists()
            if applied and not _match(destination, action["after_sha256"]):
                conflicts.append(action["destination"])
            if kind == 'copy' and (not _match(source, action['sha256'])
                                   or not _move_identity_matches(source, payload, action)):
                conflicts.append(action['source'])
        else:
            raise PermissionError("invalid authenticated journal action")
        if action.get("stage"):
            stage = _path(root, action["stage"], directory=False)
            if stage.exists() and not _match(stage, action["after_sha256"]):
                conflicts.append(action["stage"])
        if action.get("restore_stage"):
            stage = _path(root, action["restore_stage"], directory=False)
            if stage.exists() and not _match(stage, action["sha256"]):
                conflicts.append(action["restore_stage"])
        if applied and kind != "quarantine":
            _replaceable(destination)
        states.append(applied)
    return states, sorted(set(conflicts))


def undo_action(tx_id, *, journal_root, auth_key, protected_roots=(), recovery_limits=None, recovery_root=None):
    journal, payload, key = _load(tx_id, journal_root, auth_key)
    recovery_budget = _recovery_budget(journal.parent.parent, recovery_root, recovery_limits)
    if payload["status"] == "undone":
        return {"status": "undone", "tx_id": tx_id, "verification": payload.get("undo_verification", {})}
    try:
        root = _root(payload["root"], protected_roots)
        if _identity(_stat(root)) != payload["root_identity"]:
            raise ValueError("root identity was replaced")
    except (FileNotFoundError, PermissionError, ValueError):
        return {"status": "conflict", "tx_id": tx_id, "conflicts": ["root_identity"], "suspended": True}
    _journal_root(journal.parent.parent, root)
    states, conflicts = _undo_preflight(root, journal.parent, payload)
    if conflicts:
        return {"status": "conflict", "tx_id": tx_id, "conflicts": conflicts}
    restoration_bytes = sum(action.get("size", 0) for applied, action in zip(states, payload["actions"])
                            if applied and action["kind"] in {"replace", "quarantine"})
    restoration_actions = []
    for applied, action in zip(states, payload['actions']):
        if not applied or action['kind'] not in {'move', 'replace', 'quarantine'}: continue
        restoration_actions.append({'kind': 'restore', 'destination': action['source'], 'size': action.get('size', 0)})
    _brain_effect_preflight(root, restoration_actions, recovery_files=1,
        recovery_bytes=len(_canonical(payload)) * 2 + 65536, evidence_bytes=len(_canonical(payload)))
    if shutil.disk_usage(root).free < restoration_bytes + _CHUNK:
        return {"status": "conflict", "tx_id": tx_id, "conflicts": ["restoration_space"]}
    payload["status"] = "undoing"
    _signed_write_dispatch(journal, payload, key, recovery_budget)
    for index in reversed(range(len(payload["actions"]))):
        if _identity(_stat(root)) != payload["root_identity"]:
            raise ValueError("workspace root changed during undo")
        action, applied = payload["actions"][index], states[index]
        kind = action["kind"]
        payload["undo_active"] = index
        _signed_write_dispatch(journal, payload, key, recovery_budget)
        if applied:
            if kind == "mkdir":
                path = _path(root, action["destination"], directory=True)
                with os.scandir(path) as entries:
                    empty = next(entries, None) is None
                if empty:
                    path.rmdir()
            elif kind == "move":
                source = _path(root, action["source"], directory=False)
                destination = _path(root, action["destination"], missing=False, directory=False)
                if (source.exists() or not _match(destination, action["after_sha256"])
                        or not _move_identity_matches(destination, payload, action)):
                    raise ValueError("workspace changed during undo")
                os.replace(destination, source)
            elif kind in {"generate", "copy"}:
                path = _path(root, action["destination"], missing=False, directory=False)
                if not _match(path, action["after_sha256"]):
                    raise ValueError("generated output changed during undo")
                path.unlink()
            elif kind in {"replace", "quarantine"}:
                source = _path(root, action["source"], directory=False)
                if (kind == "quarantine" and source.exists()) or (kind == "replace" and not _match(source, action["after_sha256"])):
                    raise ValueError("original destination changed during undo")
                stage_name = action["restore_stage"]
                stage = _stage(root, journal.parent, action["sha256"], stage_name, resume=True)
                os.replace(stage, source)
        if action.get("directory_stage"):
            stage = _path(root, action["directory_stage"], directory=True)
            if stage.exists():
                with os.scandir(stage) as entries:
                    empty = next(entries, None) is None
                if not empty or (action.get("identity") and _identity(_stat(stage)) != action["identity"]):
                    raise ValueError("directory staging changed during undo")
                stage.rmdir()
        if action.get("stage"):
            stage = _path(root, action["stage"], directory=False)
            if stage.exists() and _match(stage, action["after_sha256"]):
                stage.unlink()
        if action.get("restore_stage"):
            stage = _path(root, action["restore_stage"], directory=False)
            if stage.exists() and _match(stage, action["sha256"]):
                stage.unlink()
        payload["undo_completed"] = len(payload["actions"]) - index
        payload["undo_active"] = None
        _signed_write_dispatch(journal, payload, key, recovery_budget)
    # Verify original paths and hashes while retaining unrelated later owner files.
    for action in payload["actions"]:
        if action.get("source"):
            path = _path(root, action["source"], missing=False, directory=False)
            if not _match(path, action["sha256"]):
                raise ValueError("undo original hash verification failed")
    for name in payload["before"]["directories"]:
        _path(root, name, missing=False, directory=True,
              git_metadata=PurePosixPath(name).name.casefold() == '.git')
    verification = {"passed": True, "original_path_hash": _digest(_file_map(payload["before"]))}
    payload.update(status="undone", undo_verification=verification)
    _signed_write_dispatch(journal, payload, key, recovery_budget)
    return {"status": "undone", "tx_id": tx_id, "verification": verification}


def recover_transactions(*, journal_root, auth_key, protected_roots=(), recovery_limits=None, recovery_root=None):
    results = []
    for payload in list_transactions(journal_root=journal_root, auth_key=auth_key):
        tx_id = payload["tx_id"]
        try:
            root = _root(payload["root"], protected_roots)
            matches = _identity(_stat(root)) == payload["root_identity"]
        except (FileNotFoundError, PermissionError, ValueError):
            matches = False
        if not matches:
            results.append({"status": "conflict", "tx_id": tx_id, "conflicts": ["root_identity"], "suspended": True})
        elif payload["status"] in {"files_committed", "brain_reconciled", "finalized"}:
            receipt = copy.deepcopy(payload["receipt"])
            receipt["status"] = "files_committed" if payload["status"] == "brain_reconciled" else payload["status"]
            if "checkpoint_hash" in payload:
                receipt["checkpoint_hash"] = payload["checkpoint_hash"]
            results.append(receipt)
        elif payload["status"] == "undone":
            results.append({"status": "undone", "tx_id": tx_id})
        else:
            results.append(undo_action(tx_id, journal_root=journal_root, auth_key=auth_key,
                                       protected_roots=protected_roots, recovery_limits=recovery_limits,
                                       recovery_root=recovery_root))
    return results


def finalize_transaction(tx_id, *, journal_root, auth_key, checkpoint_hash, recovery_limits=None, recovery_root=None):
    journal, payload, key = _load(tx_id, journal_root, auth_key)
    recovery_budget = _recovery_budget(journal.parent.parent, recovery_root, recovery_limits)
    if not isinstance(checkpoint_hash, str) or len(checkpoint_hash) != 64 or any(
            char not in "0123456789abcdef" for char in checkpoint_hash):
        raise ValueError("brain reconciliation requires a checkpoint content hash")
    if payload["status"] == "finalized":
        if payload["checkpoint_hash"] != checkpoint_hash:
            raise ValueError("transaction was already reconciled to a different checkpoint")
    elif payload["status"] in {"files_committed", "brain_reconciled"}:
        if payload.get("checkpoint_hash", checkpoint_hash) != checkpoint_hash:
            raise ValueError("transaction was already reconciled to a different checkpoint")
        payload.update(status="brain_reconciled", checkpoint_hash=checkpoint_hash)
        _signed_write(journal, payload, key, recovery_budget)
        payload["status"] = "finalized"
        _signed_write(journal, payload, key, recovery_budget)
    else:
        raise ValueError("only committed files can be reconciled with brain learning")
    return {"status": "finalized", "tx_id": tx_id, "checkpoint_hash": payload["checkpoint_hash"]}


def _migration_inspect(root, key, *, receipt_root=None):
    """Authenticate every journal and hash every ordinary blob; preserve extras."""
    root = _journal_root(root)
    checked_path(root, directory=True, must_exist=True)
    receipts_at = root if receipt_root is None else receipt_root
    payloads = {}; digests = {}; blob_digests = {}; sizes = {}; identities = {}; directories = {'': _identity(_stat(root))}
    with os.scandir(root) as entries:
        names = sorted(entry.name for entry in entries)
    for tx_id in names:
        folder = root / tx_id
        if not stat.S_ISDIR(_stat(folder).st_mode): raise PermissionError('legacy recovery contains an unexpected root file')
        directories[tx_id] = _identity(_stat(folder))
        journal, payload, _ = _load(tx_id, root, key)
        with os.scandir(folder) as entries:
            children = {entry.name for entry in entries}
        if children != {'journal.json', 'blobs'}:
            raise PermissionError('legacy recovery has pending or unknown entries; recover before migration')
        receipt = payload.get('receipt')
        if receipt is not None:
            if not isinstance(receipt, dict) or receipt.get('journal') != str(receipts_at / tx_id / 'journal.json'):
                raise PermissionError('authenticated legacy receipt has an unsupported journal reference')
        if 'journal_root' in payload or 'recovery_root' in payload:
            raise PermissionError('unsupported legacy recovery path fields require a versioned migration')
        actions = payload.get('actions')
        if not isinstance(actions, list) or not all(isinstance(action, dict) for action in actions):
            raise ValueError('legacy recovery has invalid authenticated actions')
        blobs = checked_path(folder / 'blobs', directory=True, must_exist=True)
        directories[tx_id + '/blobs'] = _identity(_stat(blobs))
        present = set()
        with os.scandir(blobs) as entries:
            for entry in entries:
                if not entry.name.endswith('.blob'): raise PermissionError('legacy recovery has an unknown blob entry')
                digest = entry.name[:-5]
                path = _blob(folder, digest)
                observed, size = _hash_file(path)
                if observed != digest: raise PermissionError('legacy recovery blob authentication failed')
                relative = path.relative_to(root).as_posix()
                digests[relative] = observed; blob_digests[relative] = observed; sizes[relative] = size
                identities[relative] = _file_identity(_stat(path))
                present.add(digest)
        required = {action[name] for action in actions for name in ('sha256', 'after_sha256') if action.get(name)}
        if not required.issubset(present): raise PermissionError('legacy recovery is missing required original or output blobs')
        relative = journal.relative_to(root).as_posix()
        digests[relative], sizes[relative] = _hash_file(journal)
        identities[relative] = _file_identity(_stat(journal))
        payloads[tx_id] = payload
    return {'payloads': payloads, 'digests': digests, 'blobs': blob_digests, 'sizes': sizes, 'identities': identities,
            'directories': directories,
            'root_identity': _identity(_stat(root))}


def _migrated_payload(payload, old_journal, new_journal):
    result = copy.deepcopy(payload)
    if result.get('receipt') is not None:
        if result['receipt'].get('journal') != str(old_journal):
            raise PermissionError('legacy journal reference does not match its authenticated location')
        result['receipt']['journal'] = str(new_journal)
    # root, before.root, actions, hashes, status and checkpoint stay unchanged.
    return result


def migrate_recovery(legacy_root, new_root, *, auth_key):
    """Publish authenticated relocated recovery while preserving the legacy tree.

    The caller holds the brain writer lock and must checkpoint every returned
    journal mapping before retiring the source. No source cleanup occurs here.
    A prepared/applying transaction stays recoverable at both verified copies.
    """
    key = _key(auth_key)
    source, destination = _journal_root(legacy_root), _journal_root(new_root)
    if _overlap(source, destination): raise PermissionError('recovery migration roots must be disjoint')
    if source.name != destination.name or len(source.name) != 32 or any(char not in '0123456789abcdef' for char in source.name):
        raise ValueError('recovery migration requires the same bound brain identity')
    if not source.exists():
        return {'status': 'not_needed', 'source_preserved': True, 'journal_mapping': {}, 'journal_root': str(destination)}
    original = _migration_inspect(source, key)
    expected = {tx_id: _migrated_payload(payload, source / tx_id / 'journal.json', destination / tx_id / 'journal.json')
                for tx_id, payload in original['payloads'].items()}
    mapping = {str(source / tx_id / 'journal.json'): str(destination / tx_id / 'journal.json') for tx_id in expected}
    category = _journal_root(destination.parent)
    budget = {'root': category, 'max_files': 60, 'max_bytes': 64 * 1024 ** 2}
    if destination.exists():
        published = _migration_inspect(destination, key)
        if published['payloads'] != expected or published['blobs'] != original['blobs']:
            raise PermissionError('existing destination recovery conflicts with authenticated legacy data')
        _recovery_preflight(budget)
        status = 'already_migrated'
    else:
        journal_bytes = [len(_canonical(_envelope(payload, key))) for payload in expected.values()]
        blob_bytes = sum(original['sizes'][relative] for relative in original['blobs'])
        _recovery_preflight(budget, extra_files=len(original['digests']),
            extra_bytes=blob_bytes + sum(journal_bytes))
        category.mkdir(parents=True, exist_ok=True)
        stage = category / ('.migration-' + destination.name + '-' + uuid.uuid4().hex)
        checked_path(stage, directory=True)
        stage.mkdir()
        try:
            for tx_id, payload in expected.items():
                folder = stage / tx_id; folder.mkdir(); (folder / 'blobs').mkdir()
                prefix = tx_id + '/'
                for relative, digest in original['blobs'].items():
                    if not relative.startswith(prefix): continue
                    _copy_blob(source / relative, stage / relative, digest)
                _signed_write(folder / 'journal.json', payload, key, budget)
            staged = _migration_inspect(stage, key, receipt_root=destination)
            if staged['payloads'] != expected or staged['blobs'] != original['blobs']:
                raise PermissionError('staged recovery migration verification failed')
            if _migration_inspect(source, key) != original:
                raise ValueError('legacy recovery changed during migration')
            if destination.exists(): raise ValueError('recovery migration destination appeared during staging')
            os.replace(stage, destination)
        except BaseException:
            # This is exclusively created unpublished scratch; the authenticated
            # source is always preserved. Never delete a published destination.
            if stage.exists():
                checked_path(stage, directory=True, must_exist=True)
                if stage.parent != category or not stage.name.startswith('.migration-' + destination.name + '-'):
                    raise PermissionError('migration scratch cleanup escaped its checked category')
                shutil.rmtree(stage)
            raise
        published = _migration_inspect(destination, key)
        if published['payloads'] != expected or published['blobs'] != original['blobs']:
            raise PermissionError('published recovery migration verification failed; legacy source retained')
        status = 'migrated'
    return {'status': status, 'verified': True, 'source_preserved': True, 'legacy_root': str(source),
            'journal_root': str(destination), 'journal_mapping': mapping, 'transactions': len(expected),
            'source_identity': original['root_identity'], 'source_snapshot_sha256': _digest(original['digests']),
            'source_files': {name: {'sha256': digest, 'size': original['sizes'][name], 'identity': original['identities'][name]}
                             for name, digest in original['digests'].items()},
            'source_directories': original['directories'],
            'retirement_requires_reference_checkpoint': True}


def _migration_roots(migration, brain_root):
    if not isinstance(migration, dict) or migration.get('verified') is not True:
        raise ValueError('verified recovery migration receipt required')
    brain = checked_path(brain_root, directory=True, must_exist=True)
    source = _journal_root(migration.get('legacy_root'))
    destination = _journal_root(migration.get('journal_root'))
    identity = destination.name
    if (len(identity) != 32 or any(char not in '0123456789abcdef' for char in identity)
            or source != brain.parent / 'recovery' / identity or destination != brain / 'recovery' / identity):
        raise PermissionError('migration receipt does not name this brain and its legacy recovery')
    return brain, source, destination


def _signed_payload_bytes(data, key):
    try:
        envelope = json.loads(data)
        payload = envelope['payload']
        if not hmac.compare_digest(envelope['hmac_sha256'], hmac.new(key, _canonical(payload), hashlib.sha256).hexdigest()):
            raise PermissionError('archived recovery authentication failed')
        return payload
    except (KeyError, TypeError, ValueError) as error:
        raise PermissionError('invalid archived authenticated recovery') from error


def _validate_metadata_backup(backup, brain, key):
    names = {'brain.json', 'BRAIN_STATUS.md', 'inbox_state.json'}
    if (not isinstance(backup, dict) or set(backup) != names or not all(type(value) is bytes for value in backup.values())
            or sum(len(value) for value in backup.values()) >= 32 * 1024 ** 2):
        raise ValueError('original three brain metadata files are required; key backups are forbidden')
    try:
        checkpoint = json.loads(backup['brain.json'])
        digest = checkpoint.pop('sha256'); signature = checkpoint.pop('hmac_sha256')
        body = _canonical(checkpoint)
        if (checkpoint.get('schema') != 'xaip-checkpoint' or not hmac.compare_digest(digest, hashlib.sha256(body).hexdigest())
                or not hmac.compare_digest(signature, hmac.new(key, body, hashlib.sha256).hexdigest())):
            raise PermissionError('original brain checkpoint authentication failed')
        extra = checkpoint.get('extra') or {}
        if (extra.get('brain_root') != str(brain)
                or extra.get('status_sha256') != hashlib.sha256(backup['BRAIN_STATUS.md']).hexdigest()
                or extra.get('inbox_sha256') != hashlib.sha256(backup['inbox_state.json']).hexdigest()):
            raise PermissionError('original brain metadata hashes or root do not match its signed checkpoint')
    except (KeyError, TypeError, ValueError) as error:
        raise PermissionError('invalid original signed brain metadata') from error


def _read_migration_archive(path, key):
    """Stream and authenticate every original archived byte without extraction."""
    checked_path(path, must_exist=True)
    if _stat(path).st_size >= 64 * 1024 ** 2: raise ValueError('migration archive exceeds its physical byte bound')
    with tarfile.open(path, 'r:xz') as archive:
        members = []; expanded = 0
        for item in archive:
            expanded += item.size
            if len(members) >= 192 or item.size >= 64 * 1024 ** 2 or expanded >= 128 * 1024 ** 2:
                raise ValueError('migration archive expanded manifest exceeds its bound')
            members.append(item)
        names = [member.name.rstrip('/') for member in members]
        if len(set(names)) != len(names) or 'migration.json' not in names:
            raise PermissionError('migration archive has duplicate or missing receipt members')
        member = archive.getmember('migration.json')
        if not member.isfile() or not 0 < member.size <= 1_000_000:
            raise ValueError('migration archive receipt exceeds its bound')
        receipt = _signed_payload_bytes(archive.extractfile(member).read(member.size + 1), key)
        if receipt.get('schema') != 'projectx-recovery-migration-archive-v1': raise ValueError('unsupported migration archive')
        files = receipt.get('source_files'); directories = receipt.get('source_directories'); metadata = receipt.get('metadata_files')
        if (not isinstance(files, dict) or len(files) > 60 or not isinstance(directories, dict)
                or len(directories) > 128 or '' not in directories
                or not isinstance(metadata, dict) or set(metadata) != {'brain.json', 'BRAIN_STATUS.md', 'inbox_state.json'}):
            raise ValueError('invalid migration archive manifest')
        for relative in directories:
            if not relative: continue
            parts = relative.split('/')
            if (len(parts[0]) != 32 or any(char not in '0123456789abcdef' for char in parts[0])
                    or len(parts) > 2 or len(parts) == 2 and parts[1] != 'blobs'):
                raise PermissionError('archive names an unsupported source directory')
        for relative, record in files.items():
            _relative(relative); parts = relative.split('/')
            if (len(parts[0]) != 32 or any(char not in '0123456789abcdef' for char in parts[0])
                    or not (len(parts) == 2 and parts[1] == 'journal.json'
                            or len(parts) == 3 and parts[1] == 'blobs' and parts[2] == record.get('sha256', '') + '.blob')):
                raise PermissionError('archive names an unsupported source file')
        expected = {'migration.json'} | {'recovery' + ('/' + name if name else '') for name in directories}
        expected |= {'recovery/' + name for name in files} | {'brain-before/' + name for name in metadata}
        if set(names) != expected: raise PermissionError('migration archive member set changed')
        backup = {}; journals = {}
        for item in members:
            name = item.name.rstrip('/')
            if name == 'migration.json': continue
            if name in {'recovery' + ('/' + relative if relative else '') for relative in directories}:
                if not item.isdir(): raise PermissionError('migration archive directory type changed')
                continue
            if not item.isfile(): raise PermissionError('migration archive contains nonordinary entries')
            if name.startswith('brain-before/'):
                relative = name[len('brain-before/'):]; record = metadata[relative]
            else:
                relative = name[len('recovery/'):]; _relative(relative); record = files[relative]
            if type(record.get('size')) is not int or not 0 <= record['size'] < 64 * 1024 ** 2 or item.size != record['size']:
                raise ValueError('migration archive member length changed')
            stream = archive.extractfile(item); digest = hashlib.sha256(); captured = bytearray()
            remaining = item.size
            while remaining:
                data = stream.read(min(_CHUNK, remaining))
                if not data: raise ValueError('migration archive member is truncated')
                digest.update(data); remaining -= len(data)
                if name.startswith('brain-before/') or relative.endswith('/journal.json'): captured.extend(data)
            if stream.read(1) or digest.hexdigest() != record['sha256']:
                raise PermissionError('migration archive original bytes failed verification')
            if name.startswith('brain-before/'): backup[relative] = bytes(captured)
            elif relative.endswith('/journal.json'):
                payload = _signed_payload_bytes(bytes(captured), key); tx_id = relative.split('/')[0]
                if payload.get('schema') != 'projectx-file-journal-v1' or payload.get('tx_id') != tx_id:
                    raise PermissionError('archived transaction identity changed')
                journals[tx_id] = payload
    return receipt, backup, journals


def archive_migrated_recovery(migration, *, brain_root, auth_key, metadata_backup=None):
    """Archive original signatures and metadata before publishing the new checkpoint."""
    key = _key(auth_key); brain, source, destination = _migration_roots(migration, brain_root)
    archive_path = destination.parent / ('legacy-' + destination.name + '.tar.xz')
    original = _migration_inspect(source, key)
    if (original['root_identity'] != migration.get('source_identity')
            or _digest(original['digests']) != migration.get('source_snapshot_sha256')):
        raise ValueError('legacy recovery changed after migration')
    pinned_files = {name: {'sha256': digest, 'size': original['sizes'][name], 'identity': original['identities'][name]}
                    for name, digest in original['digests'].items()}
    if pinned_files != migration.get('source_files') or original['directories'] != migration.get('source_directories'):
        raise ValueError('legacy recovery file or directory identities changed after migration')
    expected = {tx_id: _migrated_payload(payload, source / tx_id / 'journal.json', destination / tx_id / 'journal.json')
                for tx_id, payload in original['payloads'].items()}
    mapping = {str(source / tx_id / 'journal.json'): str(destination / tx_id / 'journal.json') for tx_id in expected}
    if migration.get('journal_mapping') != mapping: raise PermissionError('migration journal mapping changed')
    published = _migration_inspect(destination, key)
    if published['payloads'] != expected or published['blobs'] != original['blobs']:
        raise PermissionError('published recovery no longer matches the archived source')
    if archive_path.exists():
        receipt, archived_backup, journals = _read_migration_archive(archive_path, key)
        if (receipt.get('source_snapshot_sha256') != migration['source_snapshot_sha256']
                or receipt.get('legacy_root') != str(source) or receipt.get('journal_root') != str(destination)
                or journals != original['payloads'] or metadata_backup is not None and metadata_backup != archived_backup):
            raise PermissionError('existing migration archive conflicts with the original bytes')
        _validate_metadata_backup(archived_backup, brain, key)
    else:
        _validate_metadata_backup(metadata_backup, brain, key)
        receipt = {'schema': 'projectx-recovery-migration-archive-v1', 'brain_root': str(brain),
            'legacy_root': str(source), 'journal_root': str(destination), 'source_identity': original['root_identity'],
            'source_snapshot_sha256': _digest(original['digests']), 'journal_mapping': migration['journal_mapping'],
            'source_files': {name: {'sha256': digest, 'size': original['sizes'][name], 'identity': original['identities'][name]}
                             for name, digest in original['digests'].items()},
            'source_directories': original['directories'],
            'metadata_files': {name: {'sha256': hashlib.sha256(data).hexdigest(), 'size': len(data)}
                               for name, data in metadata_backup.items()}}
        encoded = _canonical(_envelope(receipt, key))
        budget = {'root': destination.parent, 'max_files': 60, 'max_bytes': 64 * 1024 ** 2}
        _recovery_preflight(budget, extra_files=1)
        temporary = archive_path.with_name(archive_path.name + '.pending')
        if temporary.exists(): raise PermissionError('pending migration archive preserved; explicit recovery required')
        remaining_capacity = budget['max_bytes'] - 1 - _recovery_usage(budget['root'])['bytes']
        physical = check_projectx_capacity(brain, extra_files=1)
        if physical is not None: remaining_capacity = min(remaining_capacity, 140 * 1024 ** 2 - 1 - physical['bytes'])
        class BoundedSink:
            def __init__(self, stream): self.stream = stream; self.used = 0
            def write(self, data):
                if self.used + len(data) > remaining_capacity: raise ValueError('migration archive exceeds recovery byte ceiling before write')
                result = self.stream.write(data); self.used += result; return result
            def __getattr__(self, name): return getattr(self.stream, name)
        try:
            with temporary.open('xb') as output:
                with tarfile.open(fileobj=BoundedSink(output), mode='w:xz') as archive:
                    for relative in sorted(original['directories']):
                        item = tarfile.TarInfo('recovery' + ('/' + relative if relative else '')); item.type = tarfile.DIRTYPE
                        archive.addfile(item)
                    for relative in sorted(original['digests']):
                        item = tarfile.TarInfo('recovery/' + relative); item.size = original['sizes'][relative]
                        with (source / relative).open('rb') as incoming: archive.addfile(item, incoming)
                    for name, data in sorted(metadata_backup.items()):
                        item = tarfile.TarInfo('brain-before/' + name); item.size = len(data); archive.addfile(item, io.BytesIO(data))
                    item = tarfile.TarInfo('migration.json'); item.size = len(encoded); archive.addfile(item, io.BytesIO(encoded))
                output.flush(); os.fsync(output.fileno())
            checked_receipt, checked_backup, journals = _read_migration_archive(temporary, key)
            if checked_receipt != receipt or checked_backup != metadata_backup or journals != original['payloads']:
                raise PermissionError('migration archive failed byte-exact verification')
            if _migration_inspect(source, key) != original: raise ValueError('legacy recovery changed during archival')
            if archive_path.exists(): raise ValueError('migration archive destination appeared during staging')
            os.replace(temporary, archive_path)
        except BaseException:
            if temporary.exists(): checked_path(temporary, must_exist=True).unlink()
            raise
    return dict(migration, archive_path=str(archive_path), archive_sha256=_hash_file(archive_path)[0],
                archive_manifest_sha256=_digest(receipt), original_metadata_archived=True)


def _no_legacy_references(value, source):
    prefix = str(source).replace('\\', '/').rstrip('/').casefold()
    operational = {'journal', 'journal_root', 'recovery_root', 'journal_path', 'receipt_path', 'transaction_path'}
    authored = {'value', 'source', 'text', 'request', 'example', 'canonical', 'content', 'evidence', 'quotation', 'provenance'}
    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            for name, item in current.items():
                if name in authored: continue
                if name in operational and isinstance(item, str):
                    path = item.replace('\\', '/').casefold()
                    if path == prefix or path.startswith(prefix + '/'):
                        raise PermissionError('signed checkpoint retains an operational legacy recovery reference')
                elif isinstance(item, (dict, list)): pending.append(item)
        elif isinstance(current, list): pending.extend(current)


def retire_migrated_recovery(migration, *, brain_root, auth_key, checkpoint_hash):
    """Remove only archived unchanged source entries after authenticated rebinding."""
    from xaip.kernel.kernel import Kernel
    key = _key(auth_key); brain, source, destination = _migration_roots(migration, brain_root)
    if not isinstance(checkpoint_hash, str) or len(checkpoint_hash) != 64:
        raise ValueError('published checkpoint file hash required')
    checkpoint_path = checked_path(brain / 'brain.json', must_exist=True)
    if _hash_file(checkpoint_path)[0] != checkpoint_hash: raise PermissionError('published checkpoint bytes changed')
    checkpoint = Kernel.read_checkpoint(checkpoint_path, auth_key=key)
    extra = checkpoint.get('extra') or {}
    if (extra.get('brain_root') != str(brain) or extra.get('brain_id') != destination.name
            or extra.get('journal_root') != str(destination)):
        raise PermissionError('signed checkpoint has not rebound this brain to migrated recovery')
    for name, field in (('BRAIN_STATUS.md', 'status_sha256'), ('inbox_state.json', 'inbox_sha256')):
        if _hash_file(checked_path(brain / name, must_exist=True))[0] != extra.get(field):
            raise PermissionError('current signed checkpoint metadata replacements are incomplete')
    if (brain / '.projectx-pending.json').exists(): raise PermissionError('brain metadata replacement is not committed')
    _no_legacy_references(checkpoint, source)
    supervisor = brain / '.companion-supervisor.json'
    if supervisor.exists(): _no_legacy_references(_signed_read(checked_path(supervisor, must_exist=True), key), source)
    archive_path = destination.parent / ('legacy-' + destination.name + '.tar.xz')
    if migration.get('archive_path') != str(archive_path) or _hash_file(archive_path)[0] != migration.get('archive_sha256'):
        raise PermissionError('verified original migration archive is required before retirement')
    receipt, backup, original_journals = _read_migration_archive(archive_path, key)
    _validate_metadata_backup(backup, brain, key)
    if (receipt.get('source_snapshot_sha256') != migration.get('source_snapshot_sha256')
            or receipt.get('source_identity') != migration.get('source_identity')
            or receipt.get('legacy_root') != str(source) or receipt.get('journal_root') != str(destination)
            or receipt.get('journal_mapping') != migration.get('journal_mapping')
            or _digest(receipt) != migration.get('archive_manifest_sha256')):
        raise PermissionError('migration archive no longer matches its verified receipt')
    published = _migration_inspect(destination, key)
    expected = {tx_id: _migrated_payload(payload, source / tx_id / 'journal.json', destination / tx_id / 'journal.json')
                for tx_id, payload in original_journals.items()}
    blobs = {relative: record['sha256'] for relative, record in receipt['source_files'].items() if relative.endswith('.blob')}
    if published['payloads'] != expected or published['blobs'] != blobs:
        raise PermissionError('live migrated recovery changed before original source retirement')
    # Verify the remaining subset so a crash during retirement can resume. Every
    # removed byte is already in both verified live recovery and its old archive.
    if source.exists():
        if _identity(_stat(source)) != receipt['source_identity']: raise PermissionError('legacy recovery root was replaced')
        pending = [source]
        while pending:
            directory = pending.pop()
            relative_directory = directory.relative_to(source).as_posix()
            if relative_directory == '.': relative_directory = ''
            if _identity(_stat(directory)) != receipt['source_directories'].get(relative_directory):
                raise PermissionError('legacy recovery directory changed before retirement')
            with os.scandir(directory) as entries:
                for entry in entries:
                    path = Path(entry.path); info = _stat(path); relative = path.relative_to(source).as_posix()
                    if stat.S_ISDIR(info.st_mode): pending.append(path); continue
                    record = receipt['source_files'].get(relative)
                    if (record is None or _file_identity(info) != record['identity'] or info.st_size != record['size']
                            or _hash_file(path)[0] != record['sha256']):
                        raise PermissionError('legacy source file changed; retirement preserved it')
        if _hash_file(checkpoint_path)[0] != checkpoint_hash: raise PermissionError('checkpoint changed before retirement effects')
        for relative, record in sorted(receipt['source_files'].items()):
            path = checked_path(source / relative)
            if not path.exists(): continue
            info = _stat(path)
            if (_file_identity(info) != record['identity'] or info.st_size != record['size'] or _hash_file(path)[0] != record['sha256']):
                raise PermissionError('legacy source changed immediately before retirement')
            path.unlink()
        for relative, pin in sorted(receipt['source_directories'].items(), key=lambda item: len(PurePosixPath(item[0]).parts), reverse=True):
            path = checked_path(source / relative, directory=True)
            if not path.exists(): continue
            if _identity(_stat(path)) != pin: raise PermissionError('legacy source directory changed before removal')
            path.rmdir()
        parent = source.parent
        if parent == brain.parent / 'recovery' and parent.exists():
            with os.scandir(parent) as entries: empty = next(entries, None) is None
            if empty: checked_path(parent, directory=True, must_exist=True).rmdir()
    return {'status': 'retired', 'verified': True, 'journal_root': str(destination), 'archive_path': str(archive_path),
            'archive_sha256': migration['archive_sha256'], 'checkpoint_hash': checkpoint_hash,
            'legacy_source_removed': not source.exists()}
