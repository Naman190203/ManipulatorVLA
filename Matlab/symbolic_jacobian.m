
%% 1. Joint variables and symbolic link dimensions
syms q1 q2 q3 q4 q5 real
syms D1 L2 L3 L4 D4 D5 real

halfpi = acos(sym(0));

%% 2. Standard DH transformation
dh = @(a, alpha, d, theta) ...
    [cos(theta), -sin(theta)*cos(alpha),  sin(theta)*sin(alpha), a*cos(theta);
     sin(theta),  cos(theta)*cos(alpha), -cos(theta)*sin(alpha), a*sin(theta);
     0,           sin(alpha),             cos(alpha),            d;
     0,           0,                      0,                     1];

%% 3. Forward Kinematics (Exact 1:1 match with T01..T45 in FWD_Equations_...m)
A1 = dh(0,  halfpi, D1,      q1 - halfpi);
A2 = dh(L2, 0,      0,       q2);
A3 = dh(L3, 0,      0,       q3);
A4 = dh(L4, halfpi, 0,       q4);          % Combines joint 4 rotation with +pi/2 X-twist
A5 = dh(0,  0,      D4 + D5, q5);          % Translates D4 + D5 along Z4 and rolls by q5

T_raw = simplify(A1 * A2 * A3 * A4 * A5);
P = simplify(T_raw(1:3, 4));
R = simplify(T_raw(1:3, 1:3));

q = [q1; q2; q3; q4; q5];
params = [D1; L2; L3; L4; D4; D5];

%% 4. Linear Jacobian
Jv = simplify(jacobian(P, q));

%% 5. Angular Jacobian
Jw = sym(zeros(3, 5));
for i = 1:5
    dR = diff(R, q(i));
    W = simplify(dR * R.');
    Jw(:, i) = simplify([W(3, 2);
                         W(1, 3);
                         W(2, 1)]);
end
Jw = simplify(Jw);

%% 6. Complete Geometric Jacobian
J = simplify([Jv; Jw]);

disp('END-EFFECTOR POSITION P:');
disp(P);

disp('COMPLETE GEOMETRIC JACOBIAN J:');
disp(J);

%% 7. Save & export MATLAB functions
save('manipulator_fk_symbolic.mat', 'T_raw', 'P', 'R', 'q1', 'q2', 'q3', 'q4', 'q5', 'D1', 'L2', 'L3', 'L4', 'D4', 'D5');
save('manipulator_jacobian_symbolic.mat', 'Jv', 'Jw', 'J', 'q', 'params');

matlabFunction(Jv, 'File', 'manipulator_Jv', 'Vars', {q, params});
matlabFunction(Jw, 'File', 'manipulator_Jw', 'Vars', {q, params});
matlabFunction(J,  'File', 'manipulator_J',  'Vars', {q, params});

disp('All symbolic FK and Jacobian files updated successfully.');