import { autoUpdater } from 'electron-updater';
import log from 'electron-log';
import { app, BrowserWindow } from 'electron';
import { execFileSync, spawnSync } from 'child_process';
import * as path from 'path';

// autoUpdater is a process-wide singleton. createWindow() can run more than once
// per process (e.g. macOS 'activate' re-creates the window after all windows are
// closed), so guard registration to happen EXACTLY once — otherwise every
// updater event listener stacks up and each IPC message fires N times.
let updaterInitialized = false;
let activeWindow: BrowserWindow | null = null;

/**
 * Returns true only for packaged builds whose binary signature can be trusted
 * for automatic update download/installation:
 *   - Unpackaged dev runs always return false.
 *   - Explicit opt-in via FEDLEARN_ALLOW_UNSIGNED_UPDATES=1 enables packaged builds.
 *   - macOS requires a valid strict deep signature from a Developer ID Application
 *     authority (rejecting ad-hoc signatures).
 *   - Windows and Linux fail closed unless FEDLEARN_ALLOW_UNSIGNED_UPDATES=1.
 */
export function isTrustedPackagedBuild(): boolean {
  if (!app?.isPackaged) {
    return false;
  }
  if (process.env.FEDLEARN_ALLOW_UNSIGNED_UPDATES === '1') {
    return true;
  }
  if (process.platform === 'darwin') {
    try {
      if (!process.resourcesPath) {
        return false;
      }
      const bundlePath = path.resolve(process.resourcesPath, '..', '..');
      execFileSync('codesign', ['--verify', '--deep', '--strict', bundlePath], {
        stdio: 'ignore',
      });
      const details = spawnSync('codesign', ['-dv', '--verbose=2', bundlePath], {
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      if (details.status !== 0) {
        return false;
      }
      const output = `${details.stdout ?? ''}\n${details.stderr ?? ''}`;
      return (
        output.includes('Authority=Developer ID Application') &&
        !output.includes('Signature=adhoc')
      );
    } catch {
      return false;
    }
  }
  return false;
}

function sendToWindow(channel: string, ...args: unknown[]) {
  if (activeWindow && !activeWindow.isDestroyed() && activeWindow.webContents && !activeWindow.webContents.isDestroyed()) {
    activeWindow.webContents.send(channel, ...args);
  }
}

export function initializeUpdater(mainWindow: BrowserWindow) {
  activeWindow = mainWindow;
  if (updaterInitialized) {
    return;
  }
  updaterInitialized = true;

  // Configure logging for the auto-updater
  autoUpdater.logger = log;
  log.transports.file.level = 'info';

  log.info('App starting... Initializing autoUpdater');

  // Auto-download an update as soon as one is found. The UpdateBanner surfaces
  // the "downloading in background… → progress → restart to install" flow, so
  // there is no separate download prompt. autoInstallOnAppQuit then applies the
  // already-downloaded update on the next quit.
  // Gate auto-download and auto-install strictly on packaged & signed builds so
  // unpackaged dev runs or unsigned local builds never auto-apply unverified updates.
  const trustedBuild = isTrustedPackagedBuild();
  autoUpdater.autoDownload = trustedBuild;
  autoUpdater.autoInstallOnAppQuit = trustedBuild;
  if (!trustedBuild) {
    log.info('[Updater] Unpackaged or unsigned build — autoDownload and autoInstallOnAppQuit disabled.');
  }

  // Let's force dev update config if not in production to test
  // NOTE: If testing locally with "npm run dev", you need to set forceDevUpdateConfig = true.
  autoUpdater.forceDevUpdateConfig = process.env.NODE_ENV === 'development';

  autoUpdater.on('checking-for-update', () => {
    log.info('Checking for update...');
  });

  autoUpdater.on('update-available', (info) => {
    log.info('Update available.');
    sendToWindow('updater:update-available', info);
  });

  autoUpdater.on('update-not-available', () => {
    log.info('Update not available.');
  });

  autoUpdater.on('error', (err) => {
    log.error('Error in auto-updater. ' + err);
  });

  autoUpdater.on('download-progress', (progressObj) => {
    let log_message = "Download speed: " + progressObj.bytesPerSecond;
    log_message = log_message + ' - Downloaded ' + progressObj.percent + '%';
    log_message = log_message + ' (' + progressObj.transferred + "/" + progressObj.total + ')';
    log.info(log_message);
    sendToWindow('updater:download-progress', progressObj);
  });

  autoUpdater.on('update-downloaded', (info) => {
    log.info('Update downloaded');
    sendToWindow('updater:update-downloaded', info);
  });

  // Check for updates immediately
  autoUpdater.checkForUpdatesAndNotify();
}
