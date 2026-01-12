"""Copyright since 2020, EPAM Systems

   This file is part of OSCI.

   OSCI is free software: you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation, either version 3 of the License, or
   (at your option) any later version.

   OSCI is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with OSCI.  If not, see <http://www.gnu.org/licenses/>."""
from pyspark.sql import SparkSession, DataFrame as SparkDataFrame
from pyspark.sql.types import StructType
from typing import Union, List, Optional
from ..utils import MetaSingleton
from ..config import Config, FileSystemType


class Session(metaclass=MetaSingleton):
    def __init__(self, spark_session=None):
        self._ssc = spark_session

    def build_session(self):
        builder = SparkSession.builder
        for param, value in Config().spark_conf.items():
            builder = builder.config(param, value)
        self._ssc = builder.getOrCreate()

    @property
    def spark_session(self) -> SparkSession:
        if self._ssc is None:
            self.build_session()
        return self._ssc

    def load_dataframe(self, paths: Union[List[str], str], schema: Optional[StructType] = None, **options) -> SparkDataFrame:
        """Return dataframe from path with given options.

        Args:
            paths: Path or list of paths to load from
            schema: Optional Spark schema. If provided, will be used to avoid schema inference issues.
            **options: Additional options to pass to Spark's read.load()
        """
        # Handle empty paths list
        if isinstance(paths, list) and len(paths) == 0:
            if schema is None:
                raise ValueError("Cannot create empty DataFrame without schema. Please provide a schema.")
            return self.spark_session.createDataFrame([], schema)

        # If schema is provided, use it to avoid inference issues
        if schema is not None:
            return self.spark_session.read.schema(schema).load(paths, **options)

        return self.spark_session.read.load(paths, **options)
