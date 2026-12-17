// DE-4: initializeUpdater must register autoUpdater listeners EXACTLY once,
// and auto-updater installation/enablement must require a trusted packaged build.

// Note: jest.config.js maps the unanchored 'electron' regex to src/__mocks__/electron.ts, which
// also matches 'electron-updater'. Provide both electron exports and autoUpdater here so imports
// from 'electron' and 'electron-updater' receive their full mock surfaces.
jest.mock('electron-updater', () => ({
  app: { isPackaged: false },
  ipcMain: { handle: jest.fn() },
  BrowserWindow: jest.fn(),
  dialog: { showOpenDialog: jest.fn() },
  safeStorage: {
    isEncryptionAvailable: jest.fn(() => true),
    encryptString: jest.fn((value: string) => Buffer.from(value, 'utf8')),
    decryptString: jest.fn((buffer: Buffer) => buffer.toString('utf8')),
  },
  autoUpdater: {
    on: jest.fn(),
    once: jest.fn(),
    logger: undefined,
    autoDownload: false,
    autoInstallOnAppQuit: false,
    forceDevUpdateConfig: false,
    checkForUpdatesAndNotify: jest.fn().mockResolvedValue(undefined),
    checkForUpdates: jest.fn().mockResolvedValue(undefined),
    quitAndInstall: jest.fn(),
  },
}));

jest.mock('dockerode', () => jest.fn().mockImplementation(() => ({})));

jest.mock('child_process', () => {
  const actual = jest.requireActual<typeof import('child_process')>('child_process');
  return {
    ...actual,
    execFileSync: jest.fn(),
    spawnSync: jest.fn(),
  };
});

import { execFileSync, spawnSync } from 'child_process';
import { app, ipcMain } from 'electron';
import { autoUpdater } from 'electron-updater';
import { initializeUpdater, isTrustedPackagedBuild } from '../main/updater';
import { registerIpcHandlers } from '../main/ipc.handlers';

describe('initializeUpdater (DE-4)', () => {
  it('registers autoUpdater listeners exactly once across repeated calls', () => {
    const on = autoUpdater.on as unknown as jest.Mock;
    const check = autoUpdater.checkForUpdatesAndNotify as unknown as jest.Mock;

    const fakeWindow = { webContents: { send: jest.fn() } } as never;

    initializeUpdater(fakeWindow);
    const afterFirst = on.mock.calls.length;
    expect(afterFirst).toBeGreaterThan(0);

    // Simulate macOS 'activate' -> createWindow() -> initializeUpdater() again.
    initializeUpdater(fakeWindow);
    const afterSecond = on.mock.calls.length;

    expect(afterSecond).toBe(afterFirst);
    expect(check).toHaveBeenCalledTimes(1);
  });
});

describe('isTrustedPackagedBuild & updater:install gate', () => {
  const originalPlatform = Object.getOwnPropertyDescriptor(process, 'platform');
  const originalResourcesPath = Object.getOwnPropertyDescriptor(process, 'resourcesPath');
  const originalAllowUnsigned = process.env.FEDLEARN_ALLOW_UNSIGNED_UPDATES;
  const mockExecFileSync = execFileSync as unknown as jest.Mock;
  const mockSpawnSync = spawnSync as unknown as jest.Mock;

  const setPlatform = (platform: NodeJS.Platform) => {
    Object.defineProperty(process, 'platform', { value: platform, configurable: true });
  };

  const setResourcesPath = (resourcesPath: string | undefined) => {
    Object.defineProperty(process, 'resourcesPath', { value: resourcesPath, configurable: true });
  };

  beforeEach(() => {
    jest.clearAllMocks();
    (app as { isPackaged: boolean }).isPackaged = false;
    delete process.env.FEDLEARN_ALLOW_UNSIGNED_UPDATES;
    setResourcesPath('/Applications/FedLearn Desktop.app/Contents/Resources');
  });

  afterAll(() => {
    (app as { isPackaged: boolean }).isPackaged = false;
    if (originalPlatform) Object.defineProperty(process, 'platform', originalPlatform);
    if (originalResourcesPath) Object.defineProperty(process, 'resourcesPath', originalResourcesPath);
    if (originalAllowUnsigned !== undefined) {
      process.env.FEDLEARN_ALLOW_UNSIGNED_UPDATES = originalAllowUnsigned;
    } else {
      delete process.env.FEDLEARN_ALLOW_UNSIGNED_UPDATES;
    }
  });

  it('returns false for unpackaged builds even when FEDLEARN_ALLOW_UNSIGNED_UPDATES=1', () => {
    (app as { isPackaged: boolean }).isPackaged = false;
    process.env.FEDLEARN_ALLOW_UNSIGNED_UPDATES = '1';
    expect(isTrustedPackagedBuild()).toBe(false);
  });

  it('darwin: returns true only when codesign --verify passes AND -dv shows Developer ID Application (non-adhoc)', () => {
    setPlatform('darwin');
    (app as { isPackaged: boolean }).isPackaged = true;
    mockExecFileSync.mockReturnValue(Buffer.from(''));
    mockSpawnSync.mockReturnValue({
      status: 0,
      stdout: '',
      stderr: 'Authority=Developer ID Application: Example Corp (TEAM123)\nTeamIdentifier=TEAM123\n',
    });

    expect(isTrustedPackagedBuild()).toBe(true);
    expect(mockExecFileSync).toHaveBeenCalledWith(
      'codesign',
      ['--verify', '--deep', '--strict', '/Applications/FedLearn Desktop.app'],
      { stdio: 'ignore' },
    );
    expect(mockSpawnSync).toHaveBeenCalledWith(
      'codesign',
      ['-dv', '--verbose=2', '/Applications/FedLearn Desktop.app'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] },
    );
  });

  it('darwin: rejects adhoc signatures', () => {
    setPlatform('darwin');
    (app as { isPackaged: boolean }).isPackaged = true;
    mockExecFileSync.mockReturnValue(Buffer.from(''));
    mockSpawnSync.mockReturnValue({
      status: 0,
      stdout: '',
      stderr: 'Authority=Developer ID Application\nSignature=adhoc\n',
    });

    expect(isTrustedPackagedBuild()).toBe(false);
  });

  it('darwin: rejects signatures without Developer ID Application authority', () => {
    setPlatform('darwin');
    (app as { isPackaged: boolean }).isPackaged = true;
    mockExecFileSync.mockReturnValue(Buffer.from(''));
    mockSpawnSync.mockReturnValue({
      status: 0,
      stdout: '',
      stderr: 'Authority=Apple Development: dev@example.com\n',
    });

    expect(isTrustedPackagedBuild()).toBe(false);
  });

  it('darwin: returns false when codesign --verify fails', () => {
    setPlatform('darwin');
    (app as { isPackaged: boolean }).isPackaged = true;
    mockExecFileSync.mockImplementation(() => {
      throw new Error('invalid signature');
    });

    expect(isTrustedPackagedBuild()).toBe(false);
    expect(mockSpawnSync).not.toHaveBeenCalled();
  });

  it.each(['win32', 'linux'] as const)(
    '%s: returns false when packaged without FEDLEARN_ALLOW_UNSIGNED_UPDATES=1, and true when opted in',
    (platform) => {
      setPlatform(platform);
      (app as { isPackaged: boolean }).isPackaged = true;

      expect(isTrustedPackagedBuild()).toBe(false);

      process.env.FEDLEARN_ALLOW_UNSIGNED_UPDATES = '1';
      expect(isTrustedPackagedBuild()).toBe(true);
    },
  );

  it('IPC updater:install refuses untrusted builds and runs quitAndInstall on trusted packaged builds', async () => {
    const fakeWindow = {
      isDestroyed: () => false,
      webContents: { send: jest.fn(), isDestroyed: () => false },
    } as never;
    registerIpcHandlers(fakeWindow);
    const installCall = (ipcMain.handle as jest.Mock).mock.calls.find(([ch]) => ch === 'updater:install');
    expect(installCall).toBeDefined();
    const handler = installCall[1] as () => Promise<{ success: boolean; error?: string }>;

    // Unpackaged -> refused
    (app as { isPackaged: boolean }).isPackaged = false;
    const denied = await handler();
    expect(denied.success).toBe(false);
    expect(denied.error).toMatch(/disabled/i);
    expect(autoUpdater.quitAndInstall).not.toHaveBeenCalled();

    // Trusted packaged build -> allowed
    setPlatform('linux');
    (app as { isPackaged: boolean }).isPackaged = true;
    process.env.FEDLEARN_ALLOW_UNSIGNED_UPDATES = '1';
    const allowed = await handler();
    expect(allowed).toEqual({ success: true });
    expect(autoUpdater.quitAndInstall).toHaveBeenCalledTimes(1);
  });
});
