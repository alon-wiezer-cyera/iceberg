/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */
package org.apache.iceberg.expressions;

import java.util.IdentityHashMap;
import java.util.Map;
import java.util.NavigableSet;
import java.util.Set;
import java.util.TreeSet;
import org.apache.iceberg.expressions.ExpressionVisitors.ExpressionVisitor;

class SortedInLiterals {
  // identity keys because hashing a literal set is the O(n) per-file cost that sorting removes
  private final Map<Set<?>, NavigableSet<?>> sortedLiteralsBySet;

  private SortedInLiterals(Map<Set<?>, NavigableSet<?>> sortedLiteralsBySet) {
    this.sortedLiteralsBySet = sortedLiteralsBySet;
  }

  @SuppressWarnings("IdentityHashMapUsage")
  static SortedInLiterals build(Expression boundExpr) {
    Map<Set<?>, NavigableSet<?>> sortedLiteralsBySet = new IdentityHashMap<>();
    ExpressionVisitors.visit(
        boundExpr,
        new ExpressionVisitor<Void>() {
          @Override
          public <T> Void predicate(BoundPredicate<T> pred) {
            if (pred.op() == Expression.Operation.IN) {
              Set<T> literalSet = pred.asSetPredicate().literalSet();
              NavigableSet<T> sortedLiterals = new TreeSet<>(pred.term().comparator());
              sortedLiterals.addAll(literalSet);
              sortedLiteralsBySet.put(literalSet, sortedLiterals);
            }

            return null;
          }
        });

    return new SortedInLiterals(sortedLiteralsBySet);
  }

  @SuppressWarnings("unchecked")
  <T> NavigableSet<T> literalsFor(Set<T> literalSet) {
    return (NavigableSet<T>) sortedLiteralsBySet.get(literalSet);
  }
}
