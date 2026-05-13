import { Parameter } from '@shared/types';

/**
 * Parse OpenSCAD source code and extract parameter definitions.
 * Supports the following formats:
 *   // param_name: min-max step step_size
 *   param_name = default_value;
 * 
 * Or simple:
 *   param_name = default_value;
 * 
 * Returns an array of Parameter objects suitable for the parametric panel.
 */
export function parseOpenSCADParameters(code: string): Parameter[] {
  const parameters: Parameter[] = [];
  const lines = code.split('\n');

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];

    // Look for variable assignments like: varname = value;
    const assignMatch = line.match(/^\s*(\$?\w+)\s*=\s*(.+?)\s*;\s*$/);
    if (!assignMatch) continue;

    const varName = assignMatch[1];
    const rawValue = assignMatch[2].trim();

    // Skip modules, function definitions, etc.
    if (varName.startsWith('module') || varName.startsWith('function') || varName.startsWith('use') || varName.startsWith('include')) continue;

    // Look at the previous line for a comment that contains range hints
    const prevLine = i > 0 ? lines[i - 1].trim() : '';
    const hintMatch = prevLine.match(/\/\/\s*(.+?):\s*(\d+)\s*-\s*(\d+)(?:\s*step\s*(\d+))?/);

    // Determine the type and value based on the raw value
    let type = detectType(rawValue);
    let value = parseValue(rawValue, type);
    let defaultValue = value;

    let range: { min?: number; max?: number; step?: number } | undefined;
    let displayName = varName;

    if (hintMatch) {
      displayName = hintMatch[1].trim();
      const min = parseFloat(hintMatch[2]);
      const max = parseFloat(hintMatch[3]);
      const step = hintMatch[4] ? parseFloat(hintMatch[4]) : 1;
      if (!isNaN(min) && !isNaN(max)) {
        range = { min, max, step };
      }
    } else {
      // Try to extract a human-readable name from the variable name
      displayName = varName
        .replace(/^\$/, '')
        .replace(/_/g, ' ')
        .replace(/\b\w/g, c => c.toUpperCase());
    }

    parameters.push({
      name: varName,
      displayName,
      value,
      defaultValue,
      type,
      range: type === 'number' ? range : undefined,
    });
  }

  return parameters;
}

/**
 * Parse OpenSCAD code and return updated code with modified parameter values.
 */
export function updateOpenSCADParameter(code: string, param: Parameter): string {
  const escapedName = param.name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const regex = new RegExp(
    `^\\s*(${escapedName}\\s*=\\s*)[^;]+;`,
    'm'
  );

  let newValue: string;
  switch (param.type) {
    case 'string':
      newValue = `"${String(param.value).replace(/"/g, '\\"')}"`;
      break;
    case 'boolean':
      newValue = String(param.value);
      break;
    case 'number':
    default:
      newValue = String(param.value);
      break;
  }

  return code.replace(regex, `$1${newValue};`);
}

function detectType(rawValue: string): 'string' | 'number' | 'boolean' {
  if (rawValue.startsWith('"') && rawValue.endsWith('"')) {
    return 'string';
  }
  if (rawValue === 'true' || rawValue === 'false') {
    return 'boolean';
  }
  // Check if it's a number (including float)
  if (!isNaN(Number(rawValue))) {
    return 'number';
  }
  return 'number'; // default fallback
}

function parseValue(rawValue: string, type: 'string' | 'number' | 'boolean'): string | number | boolean {
  switch (type) {
    case 'string':
      return rawValue.replace(/^"|"$/g, '');
    case 'number': {
      const num = Number(rawValue);
      return isNaN(num) ? 0 : num;
    }
    case 'boolean':
      return rawValue === 'true';
    default:
      return rawValue;
  }
}
