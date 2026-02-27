from flask import Flask, render_template, request, jsonify
import numpy as np
import json
import math

app = Flask(__name__)

def preprocess_expr(expr):
    """
    Pre-process expression to handle common math notation:
    - Implicit multiplication: 2x -> 2*x, y(1-y) -> y*(1-y), 2(x+1) -> 2*(x+1)
    - Fixes e constant collision: standalone 'e' as Euler's number
    """
    import re

    # Replace implicit multiplication patterns:
    # number followed by variable/function: 2x, 3y, 2sin, 2(
    expr = re.sub(r'(\d)([a-df-wyzA-Z(])', r'\1*\2', expr)
    # variable/closing paren followed by variable/opening paren: x(, y(, )(
    # but NOT function names like sin( cos( etc.
    # Pattern: a single known variable (x or y) followed by (
    expr = re.sub(r'\b([xy])\s*\(', r'\1*(', expr)
    # closing paren followed by opening paren or variable
    expr = re.sub(r'\)\s*\(', r')*(', expr)
    expr = re.sub(r'\)\s*([xy])', r')*\1', expr)

    return expr

def safe_eval(expr, x=None, y=None):
    """Safely evaluate a mathematical expression."""
    # Supported functions and constants
    allowed = {
        'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
        'asin': math.asin, 'acos': math.acos, 'atan': math.atan,
        'exp': math.exp, 'log': math.log, 'log10': math.log10,
        'sqrt': math.sqrt, 'abs': abs,
        'pi': math.pi,
        'E': math.e,   # capital E as fallback
    }
    # Only add 'e' as Euler's number if it won't shadow a variable
    allowed['e'] = math.e

    if x is not None:
        allowed['x'] = x
    if y is not None:
        allowed['y'] = y

    # Pre-process for implicit multiplication
    processed = preprocess_expr(expr)

    try:
        result = eval(processed, {"__builtins__": {}}, allowed)
        return float(result)
    except Exception as err:
        # Try original expression in case preprocessing broke something
        try:
            result = eval(expr, {"__builtins__": {}}, allowed)
            return float(result)
        except Exception:
            raise ValueError(f"Error evaluando expresión: {err}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/euler', methods=['POST'])
def euler_mejorado():
    data = request.json
    try:
        f_expr = data['f']
        x0 = float(data['x0'])
        y0 = float(data['y0'])
        h = float(data['h'])
        xf = float(data['xf'])
        exact_expr = data.get('exact', '').strip()

        xs = [x0]
        ys = [y0]
        k1s, k2s = [], []
        x, y = x0, y0

        while x + h <= xf + 1e-10:
            k1 = safe_eval(f_expr, x, y)
            k2 = safe_eval(f_expr, x + h, y + h * k1)
            k1s.append(k1)
            k2s.append(k2)
            y = y + (h / 2) * (k1 + k2)
            x = x + h
            xs.append(round(x, 10))
            ys.append(y)

        table = []
        for i in range(len(xs)):
            row = {'n': i, 'x': round(xs[i], 6), 'y': round(ys[i], 8)}
            if i < len(k1s):
                row['k1'] = round(k1s[i], 8)
                row['k2'] = round(k2s[i], 8)
            table.append(row)

        exact_ys = None
        if exact_expr:
            exact_ys = []
            for xi in xs:
                try:
                    exact_ys.append(safe_eval(exact_expr, xi))
                except:
                    exact_ys.append(None)

        return jsonify({'success': True, 'xs': xs, 'ys': ys, 'table': table, 'exact_ys': exact_ys})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/runge_kutta', methods=['POST'])
def runge_kutta():
    data = request.json
    try:
        f_expr = data['f']
        x0 = float(data['x0'])
        y0 = float(data['y0'])
        h = float(data['h'])
        xf = float(data['xf'])
        exact_expr = data.get('exact', '').strip()
        compare_euler = data.get('compare_euler', False)

        xs = [x0]
        ys = [y0]
        table = []
        x, y = x0, y0

        while x + h <= xf + 1e-10:
            k1 = safe_eval(f_expr, x, y)
            k2 = safe_eval(f_expr, x + h/2, y + h/2 * k1)
            k3 = safe_eval(f_expr, x + h/2, y + h/2 * k2)
            k4 = safe_eval(f_expr, x + h, y + h * k3)
            row = {
                'n': len(table),
                'x': round(x, 6),
                'y': round(y, 8),
                'k1': round(k1, 8),
                'k2': round(k2, 8),
                'k3': round(k3, 8),
                'k4': round(k4, 8)
            }
            table.append(row)
            y = y + (h/6) * (k1 + 2*k2 + 2*k3 + k4)
            x = x + h
            xs.append(round(x, 10))
            ys.append(y)

        # Add last row
        table.append({'n': len(table), 'x': round(xs[-1], 6), 'y': round(ys[-1], 8)})

        exact_ys = None
        if exact_expr:
            exact_ys = []
            for xi in xs:
                try:
                    exact_ys.append(safe_eval(exact_expr, xi))
                except:
                    exact_ys.append(None)

        # Euler comparison
        euler_ys = None
        if compare_euler:
            ex, ey = x0, y0
            euler_ys = [ey]
            ex_curr = x0
            while ex_curr + h <= xf + 1e-10:
                k1 = safe_eval(f_expr, ex_curr, ey)
                k2 = safe_eval(f_expr, ex_curr + h, ey + h * k1)
                ey = ey + (h/2) * (k1 + k2)
                ex_curr += h
                euler_ys.append(ey)

        return jsonify({'success': True, 'xs': xs, 'ys': ys, 'table': table, 'exact_ys': exact_ys, 'euler_ys': euler_ys})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/newton_raphson', methods=['POST'])
def newton_raphson():
    data = request.json
    try:
        f_expr = data['f']
        df_expr = data['df']
        x0 = float(data['x0'])
        tol = float(data['tol'])
        max_iter = int(data['max_iter'])

        table = []
        tangent_lines = []
        x = x0

        for i in range(max_iter):
            fx = safe_eval(f_expr, x)
            dfx = safe_eval(df_expr, x)

            if abs(dfx) < 1e-15:
                return jsonify({'success': False, 'error': 'Derivada igual a cero. El método falla.'})

            x_new = x - fx / dfx
            error = abs(x_new - x)

            table.append({
                'n': i,
                'x': round(x, 10),
                'fx': round(fx, 10),
                'dfx': round(dfx, 10),
                'x_new': round(x_new, 10),
                'error': round(error, 12)
            })

            # Tangent line: y - fx = dfx*(t - x), zero at t = x - fx/dfx
            tangent_lines.append({
                'x': x,
                'fx': fx,
                'dfx': dfx,
                'x_new': x_new
            })

            x = x_new
            if error < tol:
                break

        root = x
        # Generate function plot data
        margin = max(2, abs(root - x0) * 1.5)
        x_min = min(x0, root) - margin
        x_max = max(x0, root) + margin
        plot_xs = list(np.linspace(x_min, x_max, 300))
        plot_ys = []
        for xi in plot_xs:
            try:
                plot_ys.append(safe_eval(f_expr, xi))
            except:
                plot_ys.append(None)

        return jsonify({
            'success': True,
            'root': round(root, 10),
            'iterations': len(table),
            'table': table,
            'tangent_lines': tangent_lines,
            'plot_xs': plot_xs,
            'plot_ys': plot_ys,
            'x0': x0
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)