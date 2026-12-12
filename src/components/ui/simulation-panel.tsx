'use client';

import * as React from 'react';
import { cn } from '@/lib/utils';
import { simulationVariables } from '@/lib/canvas-theme';

interface SimulationPanelProps {
  title: string;
  caption?: string;
  children: React.ReactNode;
}

// Keep the same DOM in fullscreen so sliders and animated canvases retain state.
function SimulationPanel({ title, caption, children }: SimulationPanelProps) {
  return (
    <div className="sim-panel" style={simulationVariables as React.CSSProperties}>
      <h3 data-sim-slot="title">{title}</h3>
      {caption && <p data-sim-slot="caption">{caption}</p>}
      {children}
    </div>
  );
}

function SimulationNote({ children }: { children: React.ReactNode }) {
  return <div data-sim-slot="note">{children}</div>;
}

// Keep a main plot beside its auxiliary plot when the figure has room.
function SimulationComparison({ children }: { children: React.ReactNode }) {
  return <div data-sim-slot="comparison">{children}</div>;
}

interface LegendItem {
  color: string;
  label: React.ReactNode;
  dash?: string;
}

type LegendProps = { items: LegendItem[] } | { scale: string[]; low: string; high: string };

function SimulationLegend(props: LegendProps) {
  if ('scale' in props) {
    return (
      <div className="chart-legend" data-sim-slot="legend">
        {props.low}
        <span
          aria-hidden="true"
          style={{ background: `linear-gradient(to right, ${props.scale.join(', ')})` }}
        />
        {props.high}
      </div>
    );
  }
  const { items } = props;
  if (!items.length) return null;
  return (
    <div className="chart-legend" data-sim-slot="legend">
      {items.map(({ color, label, dash }, index) => (
        <span key={index}>
          <i
            aria-hidden="true"
            style={{
              borderColor: color,
              borderStyle: dash === 'dot' ? 'dotted' : dash?.includes('dash') ? 'dashed' : 'solid',
            }}
          />
          {label}
        </span>
      ))}
    </div>
  );
}

function SimulationLabel({
  className,
  children,
  ...props
}: React.LabelHTMLAttributes<HTMLLabelElement>) {
  return (
    <label
      className={cn('block text-sm font-medium text-[var(--text-muted)] mb-1.5', className)}
      {...props}
    >
      {children}
    </label>
  );
}

interface SimulationToggleProps {
  options: { label: string; value: string }[];
  value: string;
  onChange: (value: string) => void;
  className?: string;
}

function SimulationToggle({ options, value, onChange, className }: SimulationToggleProps) {
  return (
    <div className={cn('switch-group max-w-full', className)}>
      {options.map((opt) => (
        <button
          type="button"
          aria-pressed={value === opt.value}
          key={opt.value}
          onClick={() => onChange(opt.value)}
        >
          {opt.label}
        </button>
      ))}
    </div>
  );
}

/* ---------- SimulationSettings ---------- */

function SimulationSettings({
  className,
  children,
  ...props
}: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      data-sim-slot="settings"
      className={cn('flex flex-wrap items-center gap-3 py-3', className)}
      {...props}
    >
      {children}
    </div>
  );
}

/* ---------- SimulationConfig ---------- */

function SimulationConfig({ className, children, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div data-sim-slot="config" className={className} {...props}>
      {children}
    </div>
  );
}

/* ---------- SimulationResults ---------- */

interface SimulationResultsProps extends React.HTMLAttributes<HTMLDivElement> {
  alert?: React.ReactNode;
}

function SimulationResults({
  alert: alertContent,
  className,
  children,
  ...props
}: SimulationResultsProps) {
  return (
    <div data-sim-slot="results" className={cn('space-y-2', className)} {...props}>
      {alertContent && (
        <div className="border border-[var(--danger-border)] bg-[var(--danger-surface)] px-3 py-2 text-[var(--accent-strong)]">
          {alertContent}
        </div>
      )}
      {children}
    </div>
  );
}

function SimulationReadout({ children }: { children: React.ReactNode }) {
  return <div data-sim-slot="readout">{children}</div>;
}

/* ---------- SimulationAux ---------- */

function SimulationAux({ className, children, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div data-sim-slot="aux" className={cn('space-y-4', className)} {...props}>
      {children}
    </div>
  );
}

/* ---------- SimulationButton ---------- */

const BUTTON_VARIANTS = {
  primary: 'bg-flare hover:bg-lava text-black border-flare',
  secondary:
    'bg-[var(--surface-1)] hover:bg-[var(--surface-2)] border-[var(--border-strong)] text-[var(--text-strong)]',
  danger:
    'bg-[var(--danger-surface)] hover:bg-[var(--accent-strong)] hover:text-[var(--accent-ink)] text-[var(--accent-strong)] border-[var(--danger-border)]',
} as const;

interface SimulationButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: keyof typeof BUTTON_VARIANTS;
}

function SimulationButton({ variant = 'secondary', className, ...props }: SimulationButtonProps) {
  return (
    <button
      type="button"
      className={cn(
        'border px-3 py-2 font-mono text-xs transition-colors disabled:opacity-40',
        BUTTON_VARIANTS[variant],
        className
      )}
      {...props}
    />
  );
}

/* ---------- SimulationPlayButton ---------- */

interface SimulationPlayButtonProps {
  isRunning: boolean;
  onToggle: () => void;
  className?: string;
  disabled?: boolean;
  labels?: { play?: string; pause?: string };
}

function SimulationPlayButton({
  isRunning,
  onToggle,
  className,
  disabled,
  labels,
}: SimulationPlayButtonProps) {
  const playLabel = labels?.play ?? 'Play';
  const pauseLabel = labels?.pause ?? 'Pause';
  return (
    <SimulationButton
      variant={isRunning ? 'secondary' : 'primary'}
      onClick={onToggle}
      className={className}
      disabled={disabled}
    >
      {isRunning ? pauseLabel : playLabel}
    </SimulationButton>
  );
}

/* ---------- SimulationCheckbox ---------- */

interface SimulationCheckboxProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  className?: string;
  style?: React.CSSProperties;
}

function SimulationCheckbox({
  checked,
  onChange,
  label,
  className,
  style,
}: SimulationCheckboxProps) {
  return (
    <label
      className={cn(
        'flex items-center gap-2 text-sm text-[var(--text-muted)] cursor-pointer select-none',
        className
      )}
      style={style}
    >
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="accent-flare size-4"
      />
      {label}
    </label>
  );
}

export {
  SimulationPanel,
  SimulationComparison,
  SimulationNote,
  SimulationLegend,
  SimulationLabel,
  SimulationToggle,
  SimulationSettings,
  SimulationConfig,
  SimulationResults,
  SimulationReadout,
  SimulationAux,
  SimulationButton,
  SimulationPlayButton,
  SimulationCheckbox,
};
