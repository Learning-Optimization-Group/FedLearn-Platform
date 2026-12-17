import React, { lazy, Suspense, useEffect } from 'react';
import { Routes, Route, Link, Navigate } from 'react-router-dom';
import LoginPage from './pages/LoginPage';
import RegisterPage from './pages/RegisterPage';
import { useAuth } from './context/AuthContext';
import ProtectedRoute from './components/ProtectedRoute';
import RoleRoute from './components/RoleRoute';
import LandingPage from './pages/LandingPage';
import DiskLoader from './components/DiskLoader';
import { LayoutV2 } from './components/redesign/LayoutV2';
import { ModelsView } from './components/redesign/ModelsView';
import { MarketplaceView } from './components/redesign/MarketplaceView';
import { DatasetsView } from './components/redesign/DatasetsView';

const RoleDashboard = lazy(() =>
    import('./components/redesign/RoleDashboard').then((m) => ({ default: m.RoleDashboard })),
);
const NodeNetwork = lazy(() =>
    import('./components/redesign/NodeNetwork').then((m) => ({ default: m.NodeNetwork })),
);
const RegistryView = lazy(() =>
    import('./components/redesign/RegistryView').then((m) => ({ default: m.RegistryView })),
);
const PlaygroundView = lazy(() =>
    import('./components/redesign/PlaygroundView').then((m) => ({ default: m.PlaygroundView })),
);
const SettingsView = lazy(() =>
    import('./components/redesign/SettingsView').then((m) => ({ default: m.SettingsView })),
);
const BenchmarkDashboard = lazy(() =>
    import('./components/redesign/BenchmarkDashboard').then((m) => ({ default: m.BenchmarkDashboard })),
);
const AdminProjectsView = lazy(() =>
    import('./components/redesign/AdminProjectsView').then((m) => ({ default: m.AdminProjectsView })),
);
const AdminProjectDetail = lazy(() =>
    import('./components/redesign/AdminProjectDetail').then((m) => ({ default: m.AdminProjectDetail })),
);
const AuditLogView = lazy(() =>
    import('./components/redesign/AuditLogView').then((m) => ({ default: m.AuditLogView })),
);
const SimulationLab = lazy(() =>
    import('./components/redesign/SimulationLab').then((m) => ({ default: m.SimulationLab })),
);

const AppLoading: React.FC = () => (
    <div className="flex items-center justify-center h-screen bg-canvas text-fg">
        <DiskLoader message="Loading Application..." />
    </div>
);

const NotFoundPage: React.FC = () => (
    <div className="flex flex-col items-center justify-center h-screen gap-3 bg-canvas text-fg p-8 text-center font-sans">
        <h2 className="text-h2 text-fg">404 — Page Not Found</h2>
        <p className="text-body text-fg-muted">The page you're looking for doesn't exist.</p>
        <Link to="/" className="text-label font-medium text-accent hover:text-accent-hover transition-colors">
            Go Home
        </Link>
    </div>
);

function App() {
    const { currentUser, logout, isLoading } = useAuth();

    useEffect(() => {
        // The axios 401 interceptor dispatches `authError` for any data-route
        // 401 (cookie missing or rejected). We swallow the logout's promise
        // because there's nothing useful to do if the backend logout call
        // itself fails — local state is cleared either way.
        const handleAuthError = () => {
            void logout();
        };
        window.addEventListener('authError', handleAuthError);
        return () => {
            window.removeEventListener('authError', handleAuthError);
        };
    }, [logout]);

    if (isLoading) {
        return <AppLoading />;
    }

    return (
        <div className="App">
            <Routes>
                {/* Public */}
                <Route path="/" element={<LandingPage />} />
                <Route
                    path="/login"
                    element={currentUser ? <Navigate to="/dashboard" replace /> : <LoginPage />}
                />
                <Route
                    path="/register"
                    element={currentUser ? <Navigate to="/dashboard" replace /> : <RegisterPage />}
                />

                {/* Authenticated — single tokenized UI. /dashboard is the
                    role-aware landing (admin / owner / client). Project-
                    management surfaces are gated to owners + admins; a plain
                    USER hitting them is bounced back to /dashboard. */}
                <Route element={<ProtectedRoute />}>
                    <Route element={<LayoutV2 />}>
                        <Route path="/dashboard" element={<Suspense fallback={<AppLoading />}><RoleDashboard /></Suspense>} />
                        <Route path="/models" element={<ModelsView />} />
                        <Route path="/registry" element={<Suspense fallback={<AppLoading />}><RegistryView /></Suspense>} />
                        <Route path="/marketplace" element={<MarketplaceView />} />
                        <Route path="/playground" element={<Suspense fallback={<AppLoading />}><PlaygroundView /></Suspense>} />
                        <Route path="/settings" element={<Suspense fallback={<AppLoading />}><SettingsView /></Suspense>} />

                        {/* Owner / admin only */}
                        <Route element={<RoleRoute allow={['PROJECT_OWNER', 'PLATFORM_ADMIN']} />}>
                            <Route path="/datasets" element={<DatasetsView />} />
                            <Route path="/simulations" element={<Suspense fallback={<AppLoading />}><SimulationLab /></Suspense>} />
                        </Route>

                        {/* Admin only. /nodes is really platform user-account
                            management backed by an admin-only endpoint, so an
                            owner hitting it would only ever 403 — it lives here,
                            not in the owner block. See NodeNetwork.tsx. */}
                        <Route element={<RoleRoute allow={['PLATFORM_ADMIN']} />}>
                            <Route path="/nodes" element={<Suspense fallback={<AppLoading />}><NodeNetwork /></Suspense>} />
                            <Route path="/admin/projects" element={<Suspense fallback={<AppLoading />}><AdminProjectsView /></Suspense>} />
                            <Route path="/admin/projects/:projectId" element={<Suspense fallback={<AppLoading />}><AdminProjectDetail /></Suspense>} />
                            <Route
                                path="/admin/audit"
                                element={
                                    <Suspense fallback={<AppLoading />}>
                                        <AuditLogView />
                                    </Suspense>
                                }
                            />
                            <Route path="/admin/benchmarks" element={<Suspense fallback={<AppLoading />}><BenchmarkDashboard /></Suspense>} />
                        </Route>
                    </Route>
                </Route>

                {/* Retired /v2 split — keep old links working */}
                <Route path="/v2" element={<Navigate to="/dashboard" replace />} />
                <Route path="/v2/nodes" element={<Navigate to="/nodes" replace />} />
                <Route path="/v2/models" element={<Navigate to="/models" replace />} />
                <Route path="/v2/playground" element={<Navigate to="/playground" replace />} />
                <Route path="/v2/datasets" element={<Navigate to="/datasets" replace />} />
                <Route path="/v2/settings" element={<Navigate to="/settings" replace />} />

                <Route path="*" element={<NotFoundPage />} />
            </Routes>
        </div>
    );
}

export default App;
