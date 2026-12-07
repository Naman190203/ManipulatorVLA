
%% Joint variables and symbolic link dimensions (matching FWD_Equations_...m)
syms q1 q2 q3 q4 q5 real
syms D1 L2 L3 L4 D4 D5 real

%% Exact symbolic angles
halfpi = acos(sym(0));

%% Standard DH transformation
dh = @(a, alpha, d, theta) ...
    [cos(theta), -sin(theta)*cos(alpha),  sin(theta)*sin(alpha), a*cos(theta);
     sin(theta),  cos(theta)*cos(alpha), -cos(theta)*sin(alpha), a*sin(theta);
     0,           sin(alpha),             cos(alpha),            d;
     0,           0,                      0,                     1];

%% Individual DH transformations matching T01..T45 in FWD_Equations_...m
A1 = dh(0,  halfpi, D1, q1 - halfpi);
A2 = dh(L2, 0,      0,  q2);
A3 = dh(L3, 0,      0,  q3);
A4 = dh(L4, 0,      0,  q4);

% Fixed transformation between joints 4 and 5 (+halfpi Z-twist aligns Z4 axis)
Af = dh(-D4, halfpi, 0, halfpi);

% Joint 5 roll and end-effector extension
A5 = dh(0,  0,     -D5, q5);

%% Generalized forward kinematics
T_raw = simplify(A1 * A2 * A3 * A4 * Af * A5);

%% Extract symbolic position and orientation
P_raw = simplify(T_raw(1:3, 4));
R_raw = simplify(T_raw(1:3, 1:3));

%% Display symbolic results
disp('GENERALIZED FK - SYMBOLIC TRANSFORM');
disp(T_raw);

disp('END-EFFECTOR POSITION');
disp(P_raw);

disp('END-EFFECTOR ORIENTATION');
disp(R_raw);

%% Save symbolic results
save('manipulator_fk_symbolic.mat', ...
    'T_raw', 'P_raw', 'R_raw', ...
    'q1', 'q2', 'q3', 'q4', 'q5', ...
    'D1', 'L2', 'L3', 'L4', 'D4', 'D5');

disp('Symbolic FK saved successfully.');

%% Evaluate for specific joint angles (q1..q5 in radians)
qin_vals = deg2rad([10, 20, 25, 30, 35]);   % <-- Replace with your joint angles (rad)
qfin_vals = deg2rad([25,40,40, 50, 55]);  % <-- Replace with your joint angles (rad)

q_syms = [q1, q2, q3, q4, q5];

% Substitute q values while keeping link lengths symbolic
T_qin = simplify(subs(T_raw, q_syms, qin_vals));
P_qin = simplify(subs(P_raw, q_syms, qin_vals));
R_qin = simplify(subs(R_raw, q_syms, qin_vals));

T_qfin = simplify(subs(T_raw, q_syms, qfin_vals));
P_qfin = simplify(subs(P_raw, q_syms, qfin_vals));
R_qfin = simplify(subs(R_raw, q_syms, qfin_vals));

disp('FK WITH Q VALUES SUBSTITUTED (SYMBOLIC LINKS)');
disp(P_qin);

disp(P_qfin);
% Optional: also substitute link lengths to get double-precision numeric matrices
link_syms = [D1, L2, L3, L4, D4, D5];
link_vals = [0.20, 0.30, 0.25, 0.15, 0.05, 0.08];  % <-- Replace with your dimensions

T_numin = double(subs([T_qin], link_syms, link_vals));
P_numin = double(subs(P_qin,   link_syms, link_vals));
R_numin = double(subs(R_qin,   link_syms, link_vals));


T_numfin = double(subs([T_qfin], link_syms, link_vals));
P_numfin = double(subs(P_qfin,   link_syms, link_vals));
R_numfin = double(subs(R_qfin,   link_syms, link_vals));
disp('Initial NUMERIC END-EFFECTOR POSITION (P_num)');
disp(P_numin);

disp('Initial NUMERIC END-EFFECTOR ORIENTATION (R_num)');
disp(R_numin);



disp('Final NUMERIC END-EFFECTOR POSITION (P_num)');
disp(P_numfin);

disp('Final NUMERIC END-EFFECTOR ORIENTATION (R_num)');
disp(R_numfin);