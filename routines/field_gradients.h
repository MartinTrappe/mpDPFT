
#pragma once
#include <vector>
#include "../mpDPFT.h"

void DelField(vector<double> &InputField, int s, int method, datastruct &data);
static inline void deriv6_line(const vector<double>& F, int n, double a, bool periodic, vector<double>& D1, vector<double>& D2);
void laplacian3d(const vector<double>& field, vector<double>& out, int n, double a, bool periodic);
void DelSqrtField(vector<double> &InputField, int s, int method, datastruct &data);

